import os
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Big Data Fraud Analytics", layout="wide")

st.title("Big Data Analytics: Deteksi Transaksi Fraud (IEEE-CIS)")
st.markdown("Implementasi Pemrosesan Data Skala Besar, Klasifikasi Machine Learning, & Visualisasi Interaktif")

# Cek apakah model sudah di-training
if not os.path.exists("output/model_metrics.json"):
    st.error("File hasil model belum ada. Jalankan 'python train_bigdata_model.py' dulu di terminal.")
    st.stop()

# Load hasil evaluasi & model dari folder output
with open("output/model_metrics.json") as f:
    metrics = json.load(f)

df_sample = pd.read_csv("output/processed_sample.csv")
feat_imp = pd.read_csv("output/feature_importance.csv")
curves = np.load("output/eval_curves.npz")
model_bundle = joblib.load("output/fraud_gb_model.joblib")

# KPI utama
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sampel Transaksi Diproses", f"{metrics['total_rows']:,}")
c2.metric("Kasus Fraud Terdeteksi", f"{metrics['fraud_count']:,} ({metrics['fraud_rate']}%)")
c3.metric("Best ROC-AUC (Gradient Boosting)", metrics["Gradient Boosting"]["ROC-AUC"])
c4.metric("Best PR-AUC (Gradient Boosting)", metrics["Gradient Boosting"]["PR-AUC"])

st.divider()

# Tab halaman dashboard
tab1, tab2, tab3 = st.tabs([
    "1. Exploratory Data Analysis (EDA)",
    "2. Evaluasi Model Machine Learning",
    "3. Simulator Prediksi Fraud Real-Time"
])

# Tab 1: Grafik EDA
with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribusi Pola Jam Transaksi Fraud vs Normal")
        hourly = df_sample.groupby(["TransactionHour", "isFraud"]).size().reset_index(name="Jumlah")
        hourly["Status"] = hourly["isFraud"].map({0: "Normal (0)", 1: "Fraud (1)"})
        fig_hour = px.line(hourly, x="TransactionHour", y="Jumlah", color="Status", markers=True)
        st.plotly_chart(fig_hour, width="stretch")

    with col2:
        st.subheader("Sebaran Transaksi per Kategori Produk (ProductCD)")
        prod = df_sample.groupby(["ProductCD", "isFraud"]).size().reset_index(name="Jumlah")
        prod["Status"] = prod["isFraud"].map({0: "Normal (0)", 1: "Fraud (1)"})
        fig_prod = px.bar(prod, x="ProductCD", y="Jumlah", color="Status", barmode="group")
        st.plotly_chart(fig_prod, width="stretch")

# Tab 2: Evaluasi Model
with tab2:
    st.subheader("Perbandingan Performa Algoritma Klasifikasi")
    df_comp = pd.DataFrame({
        "Metrik": ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1-Score"],
        "Random Forest": list(metrics["Random Forest"].values()),
        "Gradient Boosting": list(metrics["Gradient Boosting"].values())
    })
    st.dataframe(df_comp, width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Kurva ROC-AUC")
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=curves["fpr_rf"], y=curves["tpr_rf"], name="Random Forest"))
        fig_roc.add_trace(go.Scatter(x=curves["fpr_gb"], y=curves["tpr_gb"], name="Gradient Boosting"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random Guess", line=dict(dash="dash")))
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig_roc, width="stretch")

    with col_b:
        st.subheader("Top 10 Feature Importance (Gradient Boosting)")
        fig_fi = px.bar(feat_imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h")
        st.plotly_chart(fig_fi, width="stretch")

# Tab 3: Simulator Prediksi
with tab3:
    st.subheader("Uji Coba Prediksi Risiko Transaksi Baru")
    col_in1, col_in2, col_in3 = st.columns(3)
    amt = col_in1.number_input("Nominal Transaksi (USD)", min_value=1.0, value=250.0)
    hour = col_in2.slider("Jam Transaksi (0 - 23)", 0, 23, 22)
    prod_cd = col_in3.selectbox("Kode Produk (ProductCD)", ["W", "H", "C", "S", "R"])

    col_in4, col_in5 = st.columns(2)
    card_net = col_in4.selectbox("Jaringan Kartu", ["visa", "mastercard", "american express", "discover"])
    device = col_in5.selectbox("Tipe Perangkat", ["desktop", "mobile", "Unknown"])

    if st.button("Hitung Skor Risiko Fraud"):
        input_row = pd.DataFrame(0, index=[0], columns=model_bundle["columns"])
        input_row["TransactionAmt"] = amt
        input_row["LogTransactionAmt"] = np.log1p(amt)
        input_row["TransactionHour"] = hour

        for col_name in [f"ProductCD_{prod_cd}", f"card4_{card_net}", f"DeviceType_{device}"]:
            if col_name in input_row.columns:
                input_row[col_name] = 1

        prob = model_bundle["model"].predict_proba(input_row)[0][1]
        st.metric("Probabilitas Fraud", f"{prob * 100:.2f}%")
        if prob >= 0.5:
            st.error("PERINGATAN: Transaksi terindikasi berisiko tinggi (FRAUD)!")
        else:
            st.success("AMAN: Transaksi terklasifikasi sebagai transaksi normal.")