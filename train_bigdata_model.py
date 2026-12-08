import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, roc_curve, confusion_matrix
)

os.makedirs("output", exist_ok=True)

# 1. Load & gabung dataset transaksi + identitas
print("1. Membaca dataset transaksi & identitas dari folder data/...")
df_trans = pd.read_csv("data/train_transaction.csv", nrows=100000)  # ambil 100rb baris biar ringan di laptop
df_id = pd.read_csv("data/train_identity.csv")

df = pd.merge(df_trans, df_id, on="TransactionID", how="left")
print(f"   Data tergabung: {df.shape[0]:,} baris x {df.shape[1]} kolom")

# 2. Preprocessing & feature engineering
print("2. Preprocessing & Feature Engineering...")
selected_cols = [
    "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
    "card1", "card2", "card4", "card6", "addr1", "dist1",
    "C1", "C2", "C13", "C14", "D1", "D15", "DeviceType"
]
df_clean = df[selected_cols].copy()

# Ekstrak jam transaksi & log nominal uang
df_clean["TransactionHour"] = (df_clean["TransactionDT"] // 3600) % 24
df_clean["LogTransactionAmt"] = np.log1p(df_clean["TransactionAmt"])

# Simpan sample bersih buat grafik EDA di dashboard
df_clean.to_csv("output/processed_sample.csv", index=False)

# Isi missing values
num_cols = df_clean.select_dtypes(include=[np.number]).columns
cat_cols = df_clean.select_dtypes(include=["object"]).columns

df_clean[num_cols] = df_clean[num_cols].fillna(-999)
df_clean[cat_cols] = df_clean[cat_cols].fillna("Unknown")

# One-hot encoding kolom kategorikal
df_encoded = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True)

# Split fitur (X), target (y), dan data train-test (80:20)
X = df_encoded.drop(columns=["isFraud", "TransactionDT"])
y = df_encoded["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Training model Random Forest & Gradient Boosting
print("3. Melatih model Random Forest & Gradient Boosting...")
rf_model = RandomForestClassifier(
    n_estimators=100, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
)
gb_model = GradientBoostingClassifier(
    n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
)

rf_model.fit(X_train, y_train)
gb_model.fit(X_train, y_train)

# Prediksi data test
rf_probs = rf_model.predict_proba(X_test)[:, 1]
rf_preds = rf_model.predict(X_test)

gb_probs = gb_model.predict_proba(X_test)[:, 1]
gb_preds = gb_model.predict(X_test)

# 4. Hitung metrik evaluasi & simpan output
metrics = {
    "total_rows": int(len(df_clean)),
    "fraud_count": int(y.sum()),
    "fraud_rate": round(float(y.mean() * 100), 2),
    "Random Forest": {
        "ROC-AUC": round(float(roc_auc_score(y_test, rf_probs)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, rf_probs)), 4),
        "Precision": round(float(precision_score(y_test, rf_preds)), 4),
        "Recall": round(float(recall_score(y_test, rf_preds)), 4),
        "F1-Score": round(float(f1_score(y_test, rf_preds)), 4),
    },
    "Gradient Boosting": {
        "ROC-AUC": round(float(roc_auc_score(y_test, gb_probs)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, gb_probs)), 4),
        "Precision": round(float(precision_score(y_test, gb_preds)), 4),
        "Recall": round(float(recall_score(y_test, gb_preds)), 4),
        "F1-Score": round(float(f1_score(y_test, gb_preds)), 4),
    }
}

with open("output/model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Simpan data kurva ROC & confusion matrix
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
fpr_gb, tpr_gb, _ = roc_curve(y_test, gb_probs)
np.savez(
    "output/eval_curves.npz",
    fpr_rf=fpr_rf, tpr_rf=tpr_rf,
    fpr_gb=fpr_gb, tpr_gb=tpr_gb,
    cm_gb=confusion_matrix(y_test, gb_preds)
)

# Ambil top 10 fitur paling berpengaruh
feat_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": gb_model.feature_importances_
}).sort_values(by="Importance", ascending=False).head(10)
feat_imp.to_csv("output/feature_importance.csv", index=False)

# Simpan model untuk simulasi di dashboard
joblib.dump({"model": gb_model, "columns": list(X.columns)}, "output/fraud_gb_model.joblib")

# Simpan grafik statis PNG
print("4. Menyimpan visualisasi statis Matplotlib...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={metrics['Random Forest']['ROC-AUC']})")
axes[0].plot(fpr_gb, tpr_gb, label=f"Gradient Boosting (AUC={metrics['Gradient Boosting']['ROC-AUC']})")
axes[0].plot([0, 1], [0, 1], "k--")
axes[0].set_title("Kurva ROC-AUC Model")
axes[0].legend()

sns.barplot(data=feat_imp, x="Importance", y="Feature", ax=axes[1], color="#1f77b4")
axes[1].set_title("Top 10 Fitur Paling Berpengaruh")
plt.tight_layout()
plt.savefig("output/bigdata_summary_charts.png", dpi=200)
print("SELESAI! Semua output & model tersimpan di folder output/.")