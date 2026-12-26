import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

os.makedirs("models", exist_ok=True)
os.makedirs("assets", exist_ok=True)

# 1. Load dataset gabungan
df = pd.read_csv("data/moozy_merged.csv")
print("Ukuran dataset awal:", df.shape)

# Encode cow_id menjadi angka
le_cow = LabelEncoder()
df["cow_encoded"] = le_cow.fit_transform(df["cow_id"].astype(str))
joblib.dump(le_cow, "models/le_cow.pkl")

# Simpan ringkasan distribusi data untuk Grafik Tab 3
summary_df = df.groupby("stress_level")["milk_weight_kg"].agg(["count", "mean"]).reset_index()
summary_df.to_csv("models/dataset_summary.csv", index=False)

# 12 Fitur asli dari MmCows
FEATURES = [
    "temperature_C", "humidity_per", "THI",
    "Temperature", "Dew Point", "Humidity", "Speed", "Gust", "Pressure", "Solar",
    "cow_encoded", "DIM", "hour"
]

X = df[FEATURES]
y_cls = df["stress_level"]
y_reg = df["milk_weight_kg"]

X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
    X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
)

# 2. Klasifikasi Risiko Stres Panas
print("\n=== Training Klasifikasi Stres Panas ===")
xgb_cls = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42, eval_metric="mlogloss")
xgb_cls.fit(X_train, y_cls_train)
pred_xgb_cls = xgb_cls.predict(X_test)
acc_xgb = accuracy_score(y_cls_test, pred_xgb_cls)
f1_xgb = f1_score(y_cls_test, pred_xgb_cls, average="weighted")

lgb_cls = LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42, verbose=-1)
lgb_cls.fit(X_train, y_cls_train)
pred_lgb_cls = lgb_cls.predict(X_test)
acc_lgb = accuracy_score(y_cls_test, pred_lgb_cls)
f1_lgb = f1_score(y_cls_test, pred_lgb_cls, average="weighted")

print(f"XGBoost  -> Accuracy: {acc_xgb:.4f} | F1-Score: {f1_xgb:.4f}")
print(f"LightGBM -> Accuracy: {acc_lgb:.4f} | F1-Score: {f1_lgb:.4f}")

# 3. Regresi Produksi Susu (kg)
print("\n=== Training Regresi Produksi Susu ===")
xgb_reg = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42)
xgb_reg.fit(X_train, y_reg_train)
pred_xgb_reg = xgb_reg.predict(X_test)
rmse_xgb = np.sqrt(mean_squared_error(y_reg_test, pred_xgb_reg))
r2_xgb = r2_score(y_reg_test, pred_xgb_reg)

lgb_reg = LGBMRegressor(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42, verbose=-1)
lgb_reg.fit(X_train, y_reg_train)
pred_lgb_reg = lgb_reg.predict(X_test)
rmse_lgb = np.sqrt(mean_squared_error(y_reg_test, pred_lgb_reg))
r2_lgb = r2_score(y_reg_test, pred_lgb_reg)

print(f"XGBoost  -> RMSE: {rmse_xgb:.4f} | R2: {r2_xgb:.4f}")
print(f"LightGBM -> RMSE: {rmse_lgb:.4f} | R2: {r2_lgb:.4f}")

# 4. Simpan model, default cuaca, & metrik
joblib.dump(xgb_cls, "models/xgb_stress.pkl")
joblib.dump(lgb_cls, "models/lgb_stress.pkl")
joblib.dump(xgb_reg, "models/xgb_milk.pkl")
joblib.dump(lgb_reg, "models/lgb_milk.pkl")

defaults = X.median().to_dict()
with open("models/feature_defaults.json", "w") as f:
    json.dump(defaults, f, indent=4)

metrics = {
    "XGBoost": {"Accuracy (%)": round(acc_xgb * 100, 2), "F1-Score (%)": round(f1_xgb * 100, 2), "RMSE (kg)": round(rmse_xgb, 3), "R2 Score": round(r2_xgb, 3)},
    "LightGBM": {"Accuracy (%)": round(acc_lgb * 100, 2), "F1-Score (%)": round(f1_lgb * 100, 2), "RMSE (kg)": round(rmse_lgb, 3), "R2 Score": round(r2_lgb, 3)}
}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# 5. Grafik Perbandingan Akurasi
plt.figure(figsize=(6, 4))
models_name = ["XGBoost", "LightGBM"]
acc_scores = [acc_xgb * 100, acc_lgb * 100]
sns.barplot(x=models_name, y=acc_scores, palette=["#2196F3", "#4CAF50"])
plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("Perbandingan Akurasi: XGBoost vs LightGBM")
for i, v in enumerate(acc_scores):
    plt.text(i, v + 1, f"{v:.2f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("assets/model_comparison.png", dpi=150)

print("\nSelesai! Semua model tersimpan di 'models/' dan grafik di 'assets/model_comparison.png'.")