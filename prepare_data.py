import os
import glob
import pandas as pd

print("1. Membaca data THI (data/thi/average.csv)...")
thi_df = pd.read_csv("data/thi/average.csv")
thi_df["dt"] = pd.to_datetime(thi_df["timestamp"], unit="s")
thi_df["date"] = thi_df["dt"].dt.date

print("2. Membaca & menggabungkan data Weather (data/weather/*.xlsx)...")
weather_files = sorted(glob.glob("data/weather/*.xlsx"))
weather_list = []
for f in weather_files:
    fname = os.path.basename(f).replace(".xlsx", "")
    w = pd.read_excel(f)
    w["date"] = pd.to_datetime(fname, format="%m_%d_%Y").date()
    for col in ["Temperature", "Dew Point", "Humidity", "Speed", "Gust", "Pressure", "Solar"]:
        if col in w.columns:
            w[col] = w[col].astype(str).str.extract(r"([-+]?\d*\.?\d+)").astype(float)
    weather_list.append(w)

weather_df = pd.concat(weather_list, ignore_index=True)
weather_daily = weather_df.groupby("date")[
    ["Temperature", "Dew Point", "Humidity", "Speed", "Gust", "Pressure", "Solar"]
].mean().reset_index()

print("3. Membaca & menggabungkan data Susu (data/milk/C*.csv)...")
milk_files = sorted(glob.glob("data/milk/C*.csv"))
milk_list = []
for f in milk_files:
    cow_id = os.path.basename(f).replace(".csv", "")
    m = pd.read_csv(f)
    m["cow_id"] = cow_id
    m["date"] = pd.to_datetime(m["timestamp"], unit="s").dt.date
    milk_list.append(m)

milk_df = pd.concat(milk_list, ignore_index=True)

print("4. Menggabungkan semua dataset...")
env_df = pd.merge(thi_df, weather_daily, on="date", how="left")
merged = pd.merge(env_df, milk_df[["date", "cow_id", "milk_weight_kg", "DIM"]], on="date", how="inner")

merged["temperature_C"] = ((merged["temperature_F"] - 32) * 5 / 9).round(2)
merged["month"] = merged["dt"].dt.month
merged["day"] = merged["dt"].dt.day
merged["hour"] = merged["dt"].dt.hour

def get_stress(thi):
    if thi < 72:
        return 0  # Normal
    elif thi < 80:
        return 1  # Waspada
    else:
        return 2  # Bahaya

merged["stress_level"] = merged["THI"].apply(get_stress)
merged = merged.dropna().reset_index(drop=True)

print(f"Ukuran dataset gabungan: {merged.shape[0]} baris x {merged.shape[1]} kolom")
merged.to_csv("data/moozy_merged.csv", index=False)
print("Selesai! Tersimpan di data/moozy_merged.csv")