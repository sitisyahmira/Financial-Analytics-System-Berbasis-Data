import streamlit as st
import pandas as pd
import duckdb
import plotly.express as px
import numpy as np
import os
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest

#######################################
# PAGE SETUP
#######################################
st.set_page_config(
    page_title="💳 Financial Analytics System",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("💳 Financial Analytics System")
st.caption("Analisis Rasio, Deteksi Anomali, dan Prediksi Risiko Transaksi Digital")

#######################################
# LOAD API (Optional AI)
#######################################
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if GROQ_API_KEY:
    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY)
else:
    client = None

#######################################
# AI COMMENTARY
#######################################
def generate_ai_commentary(summary_df):
    if not client:
        return "⚠️ AI Commentary tidak aktif (API Key belum diatur)."

    prompt = f"""
    Berikut ringkasan analisis transaksi digital:
    {summary_df.to_string(index=False)}

    Buat analisis dalam bahasa Indonesia yang mencakup:
    - Rasio transaksi
    - Indikasi risiko
    - Potensi anomali
    - Rekomendasi singkat
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content

#######################################
# DATA UPLOAD
#######################################
uploaded_file = st.file_uploader(
    "📂 Upload Data Transaksi Digital",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)

    st.subheader("📜 Data Preview")
    st.dataframe(df.head())

    required_cols = ["date", "amount", "transaction_type", "category", "payment_method"]

    if not all(col in df.columns for col in required_cols):
        st.warning("⚠️ Data belum memenuhi struktur transaksi digital.")
    else:
        #######################################
        # ANALISIS RASIO TRANSAKSI
        #######################################
        st.subheader("📊 Analisis Rasio Transaksi")

        ratio_query = """
        SELECT 
            transaction_type,
            COUNT(*) AS total_transaksi,
            SUM(amount) AS total_nilai,
            AVG(amount) AS rata_rata
        FROM df
        GROUP BY transaction_type
        """
        ratio_df = duckdb.sql(ratio_query).df()

        st.dataframe(ratio_df)

        fig_ratio = px.bar(
            ratio_df,
            x="transaction_type",
            y="total_nilai",
            title="Total Nilai Transaksi per Jenis"
        )
        st.plotly_chart(fig_ratio, use_container_width=True)

        #######################################
        # DETEKSI ANOMALI
        #######################################
        st.subheader("🚨 Deteksi Anomali Transaksi")

        model = IsolationForest(contamination=0.05, random_state=42)
        df["anomaly"] = model.fit_predict(df[["amount"]])

        anomaly_df = df[df["anomaly"] == -1]
        st.write(f"Jumlah transaksi anomali terdeteksi: {len(anomaly_df)}")
        st.dataframe(anomaly_df.head())

        #######################################
        # PREDIKSI RISIKO SEDERHANA
        #######################################
        st.subheader("📈 Prediksi Risiko Transaksi")

        df["date"] = pd.to_datetime(df["date"])
        daily = df.groupby("date")["amount"].sum().reset_index()

        daily["risk_score"] = daily["amount"].rolling(7).std()

        fig_risk = px.line(
            daily,
            x="date",
            y="risk_score",
            title="Prediksi Risiko Transaksi (Volatilitas)"
        )
        st.plotly_chart(fig_risk, use_container_width=True)

        #######################################
        # AI COMMENTARY
        #######################################
        st.subheader("🤖 AI Financial Insight")
        ai_text = generate_ai_commentary(ratio_df)
        st.write(ai_text)
else:
    st.info("⬆️ Upload data transaksi digital untuk memulai analisis.")
