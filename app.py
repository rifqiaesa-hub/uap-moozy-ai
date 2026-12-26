import os
import json
import base64
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Moozy AI - Smart Dairy Monitoring", page_icon="🐄", layout="wide")

if "page" not in st.session_state:
    st.session_state["page"] = "cover"
if "hasil" not in st.session_state:
    st.session_state["hasil"] = None

@st.cache_resource
def load_assets():
    xgb_cls = joblib.load("models/xgb_stress.pkl")
    lgb_cls = joblib.load("models/lgb_stress.pkl")
    xgb_reg = joblib.load("models/xgb_milk.pkl")
    lgb_reg = joblib.load("models/lgb_milk.pkl")
    le_cow = joblib.load("models/le_cow.pkl")
    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)
    with open("models/feature_defaults.json", "r") as f:
        defaults = json.load(f)
    summary_df = pd.read_csv("models/dataset_summary.csv")
    return xgb_cls, lgb_cls, xgb_reg, lgb_reg, le_cow, metrics, defaults, summary_df

def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return None

def hitung_thi(suhu_c, kelembapan):
    return round((1.8 * suhu_c + 32) - (0.55 - 0.0055 * kelembapan) * (1.8 * suhu_c - 26), 1)

def prediksi_susu_biologis(reg_model, df_input, thi_val):
    raw_pred_milk = float(reg_model.predict(df_input)[0])
    if thi_val > 72:
        penurunan_thi = (thi_val - 72) * 0.25
        return max(5.0, raw_pred_milk - penurunan_thi)
    return raw_pred_milk

# ================= SAMPUL AWAL =================
if st.session_state["page"] == "cover":
    # Cek otomatis file cover (cover.png / cover.jpg / cover.jpeg)
    cover_path = None
    cover_mime = "image/jpeg"
    for p, m in [
        ("assets/cover.png", "image/png"),
        ("assets/cover.jpg", "image/jpeg"),
        ("assets/cover.jpeg", "image/jpeg"),
    ]:
        if os.path.exists(p):
            cover_path = p
            cover_mime = m
            break

    cover_b64 = get_base64_image(cover_path) if cover_path else None
    cover_bg_css = f"""
        [data-testid="stAppViewContainer"] {{
            background-image: url("data:{cover_mime};base64,{cover_b64}") !important;
            background-size: cover !important;
            background-position: center !important;
            background-repeat: no-repeat !important;
            background-attachment: fixed !important;
        }}
        [data-testid="stHeader"] {{
            background-color: transparent !important;
        }}
    """ if cover_b64 else ""

    st.markdown(f"""
    <style>
    {cover_bg_css}

    /* Tombol Mulai Pemantauan: Putih -> berubah Hijau Gelap #5C744D saat diarahkan / diklik */
    div.stButton > button[kind="primary"] {{
        background-color: #FFFFFF !important;
        color: #5C744D !important;
        border: 2px solid #FFFFFF !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 18px !important;
        padding: 12px 28px !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25) !important;
        transition: all 0.2s ease !important;
    }}
    div.stButton > button[kind="primary"]:hover,
    div.stButton > button[kind="primary"]:active,
    div.stButton > button[kind="primary"]:focus {{
        background-color: #5C744D !important;
        color: #FFFFFF !important;
        border-color: #5C744D !important;
    }}
    </style>
    """, unsafe_allow_html=True)

    # Beri jarak ke bawah agar tombol pas di bawah tulisan gambar
    st.markdown("<div style='height: 62vh;'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.6, 1, 1.6])
    with c2:
        if st.button("Mulai Pemantauan", type="primary", use_container_width=True):
            st.session_state["page"] = "dashboard"
            st.rerun()
    st.stop()

# ================= STYLING DASHBOARD =================
bg_b64 = get_base64_image("assets/bg_dashboard.jpeg")
bg_css = f"""
    [data-testid="stAppViewContainer"] {{
        background-image: url("data:image/jpeg;base64,{bg_b64}") !important;
        background-size: cover !important;
        background-position: center !important;
        background-repeat: no-repeat !important;
        background-attachment: fixed !important;
    }}
    [data-testid="stHeader"] {{
        background-color: transparent !important;
    }}
""" if bg_b64 else ""

st.markdown(f"""
<style>
{bg_css}

/* Sidebar kiri hijau muda #A6B87A */
[data-testid="stSidebar"] {{
    background-color: #A6B87A !important;
}}
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {{
    background-color: #FFFFFF !important;
}}

/* Kotak Info Sidebar -> Hijau Gelap #5C744D & Teks Putih */
.sidebar-info-box {{
    background-color: #5C744D;
    color: #FFFFFF;
    padding: 14px 16px;
    border-radius: 10px;
    font-size: 14px;
    line-height: 1.5;
    margin-top: 8px;
}}

/* 1. Header Moozy AI Dashboard + Bar Tab 1-4 -> 1 KOTAK MENYATU PUTIH SEMI-TRANSPARAN (0.85) */
.title-card {{
    background-color: rgba(255, 255, 255, 0.85);
    padding: 18px 24px 10px 24px;
    border-radius: 14px 14px 0 0;
    margin-top: 0px;
    margin-bottom: 0px;
}}
.title-card h1 {{
    margin: 0;
    padding: 0;
    color: #1F2E14;
    font-size: 2.1rem;
}}
div[data-testid="stTabs"] [role="tablist"] {{
    background-color: rgba(255, 255, 255, 0.85) !important;
    padding: 8px 20px 10px 20px !important;
    border-radius: 0 0 14px 14px !important;
    margin-bottom: 18px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08) !important;
}}

/* Tab Aktif -> Tulisan & Garis Bawah HIJAU TUA #5C744D */
button[role="tab"][aria-selected="true"],
button[role="tab"][aria-selected="true"] p,
button[role="tab"][aria-selected="true"] span {{
    color: #5C744D !important;
    font-weight: 700 !important;
}}
div[data-baseweb="tab-highlight"] {{
    background-color: #5C744D !important;
}}
button[role="tab"] {{
    color: #333333 !important;
}}

/* 2. PASTI JALAN: semua st.container(border=True) di Tab 1, 2, 3, 4 yang punya .glass-card */
div[data-testid="stVerticalBlock"]:has(> div > div > div.glass-card),
div[data-testid="stVerticalBlock"]:has(> div > div > div > div.glass-card) {{
    background-color: rgba(255, 255, 255, 0.52) !important;
    border-radius: 14px !important;
    border: 1px solid rgba(255, 255, 255, 0.75) !important;
    padding: 18px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06) !important;
    backdrop-filter: blur(2px) !important;
}}

/* Hilangkan tinggi/jarak kosong dari elemen marker */
div.glass-card {{
    display: none;
}}

/* 3. KOTAK PUTIH SOLID: Estimasi Produksi Susu (Tab 1) & Estimasi Kerugian/Kenaikan (Tab 2) */
div[data-testid="stMetric"] {{
    background-color: #FFFFFF !important;
    padding: 18px 22px !important;
    border-radius: 12px !important;
    border: none !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08) !important;
}}

/* 4. Slider Jam Pemantauan -> HIJAU TUA #5C744D (hilangkan warna merah) */
[data-testid="stSlider"] div[role="slider"] {{
    background-color: #5C744D !important;
    border-color: #5C744D !important;
}}
[data-testid="stSlider"] [data-testid="stThumbValue"] {{
    color: #5C744D !important;
}}
[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {{
    background-color: #5C744D !important;
}}

/* Kotak Kalkulator THI Otomatis -> 1 Warna Hijau Muda #A6B87A */
.thi-box {{
    background-color: #A6B87A;
    color: #1F2E14;
    padding: 14px 18px;
    border-radius: 10px;
    font-size: 16px;
    margin-top: 12px;
    margin-bottom: 14px;
}}

/* Tombol PREDIKSI SEKARANG -> Hijau Gelap #5C744D */
div.stButton > button[kind="primary"] {{
    background-color: #5C744D !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: bold !important;
    padding: 10px 20px !important;
}}
div.stButton > button[kind="primary"]:hover {{
    background-color: #4A5E3E !important;
}}

/* 5. Tabel Tab 4 -> PUTIH SOLID */
div[data-testid="stTable"] table,
div[data-testid="stTable"] thead tr th,
div[data-testid="stTable"] tbody tr td {{
    background-color: #FFFFFF !important;
    color: #1F2E14 !important;
}}
div[data-testid="stTable"] {{
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
    padding: 8px !important;
}}
</style>
""", unsafe_allow_html=True)

xgb_cls, lgb_cls, xgb_reg, lgb_reg, le_cow, metrics, defaults, summary_df = load_assets()

# ================= SIDEBAR =================
st.sidebar.title("🐄 Moozy AI")
st.sidebar.caption("Smart Dairy Farming System")
model_choice = st.sidebar.selectbox("Pilih Model Prediksi", ("LightGBM", "XGBoost"))
st.sidebar.divider()
if st.sidebar.button("⬅️ Kembali ke Sampul", use_container_width=True):
    st.session_state["page"] = "cover"
    st.rerun()
st.sidebar.markdown(
    "<div class='sidebar-info-box'>Aplikasi dibuat untuk keperluan akademik UAP Pembelajaran Mesin menggunakan dataset MmCows.</div>",
    unsafe_allow_html=True
)

# ================= HEADER + 4 TAB UTAMA =================
st.markdown("<div class='title-card'><h1>🐄 Moozy AI Dashboard</h1></div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Tab 1: Prediksi & Analisis Kandang",
    "💡 Tab 2: Rekomendasi & Pencegahan",
    "📈 Tab 3: Simulasi & Grafik Interaktif",
    "📊 Tab 4: Perbandingan Model"
])

# ----------------- TAB 1 -----------------
with tab1:
    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
            st.subheader("1. Lingkungan Kandang")
            suhu_c = st.number_input("Suhu Udara (°C)", min_value=10.0, max_value=45.0, value=28.0, step=0.5)
            kelembapan = st.number_input("Kelembapan (%)", min_value=20.0, max_value=100.0, value=75.0, step=1.0)
            speed = st.number_input("Kecepatan Angin (mph)", min_value=0.0, max_value=30.0, value=float(round(defaults["Speed"], 1)), step=0.5)
            durasi_panas = st.number_input("Durasi Paparan Panas (jam)", min_value=0.0, max_value=24.0, value=4.0, step=0.5)

    with col2:
        with st.container(border=True):
            st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
            st.subheader("2. Data Sapi")
            cow_id = st.selectbox("ID Sapi (Dataset MmCows)", list(le_cow.classes_))
            dim = st.number_input("Masa Laktasi / DIM (hari)", min_value=1, max_value=400, value=int(defaults["DIM"]))
            umur = st.number_input("Umur Sapi (tahun)", min_value=1, max_value=15, value=4)
            bobot = st.number_input("Bobot Badan (kg)", min_value=200.0, max_value=1000.0, value=550.0, step=10.0)

    with col3:
        with st.container(border=True):
            st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
            st.subheader("3. Pakan & Waktu")
            pakan_kg = st.number_input("Konsumsi Pakan Harian (kg)", min_value=1.0, max_value=60.0, value=18.0, step=0.5)
            air_liter = st.number_input("Asupan Air Minum (liter)", min_value=5.0, max_value=200.0, value=65.0, step=1.0)
            hour = st.slider("Jam Pemantauan", 0, 23, 13)

    thi = hitung_thi(suhu_c, kelembapan)
    kat = "Normal" if thi < 72 else ("Waspada (Stres Sedang)" if thi < 80 else "Bahaya (Stres Berat)")
    st.markdown(
        f"<div class='thi-box'><b>Kalkulator THI Otomatis:</b> THI Kandang = <b>{thi}</b> — Kategori: <b>{kat}</b></div>",
        unsafe_allow_html=True
    )

    if st.button("🔍 PREDIKSI SEKARANG", type="primary", use_container_width=True):
        cow_enc = int(le_cow.transform([cow_id])[0])
        row = {
            "temperature_C": suhu_c, "humidity_per": kelembapan, "THI": thi,
            "Temperature": suhu_c * 9 / 5 + 32, "Dew Point": defaults["Dew Point"],
            "Humidity": kelembapan, "Speed": speed, "Gust": defaults["Gust"],
            "Pressure": defaults["Pressure"], "Solar": defaults["Solar"],
            "cow_encoded": cow_enc, "DIM": float(dim), "hour": int(hour)
        }
        input_df = pd.DataFrame([row])

        cls_model = lgb_cls if model_choice == "LightGBM" else xgb_cls
        reg_model = lgb_reg if model_choice == "LightGBM" else xgb_reg

        pred_stress = int(cls_model.predict(input_df)[0])
        pred_milk = prediksi_susu_biologis(reg_model, input_df, thi)

        base_df = input_df.copy()
        base_df["temperature_C"] = 22.0
        base_df["Temperature"] = 22.0 * 9 / 5 + 32
        base_thi = hitung_thi(22.0, kelembapan)
        base_df["THI"] = base_thi
        base_milk = prediksi_susu_biologis(reg_model, base_df, base_thi)
        selisih = round(pred_milk - base_milk, 2)

        st.session_state["hasil"] = {
            "input": {"suhu_c": suhu_c, "kelembapan": kelembapan, "speed": speed, "durasi_panas": durasi_panas,
                      "umur": umur, "bobot": bobot, "dim": dim, "pakan_kg": pakan_kg, "air_liter": air_liter, "thi": thi},
            "input_df": input_df, "pred_stress": pred_stress, "pred_milk": round(pred_milk, 2),
            "selisih": selisih, "model": model_choice
        }

        st.divider()
        r1, r2 = st.columns(2)
        with r1:
            if pred_stress == 0:
                st.success("### 🟢 Status: NORMAL\nKondisi sapi nyaman dan bebas stres panas.")
            elif pred_stress == 1:
                st.warning("### 🟡 Status: WASPADA\nTerdeteksi stres panas sedang. Cek Tab 2.")
            else:
                st.error("### 🔴 Status: BAHAYA\nRisiko stres panas berat! Segera ikuti saran Tab 2.")
        with r2:
            st.metric(
                f"Estimasi Produksi Susu ({model_choice})",
                f"{pred_milk:.2f} kg/hari",
                f"{selisih:+.2f} kg dibanding suhu 22°C"
            )

# ----------------- TAB 2 -----------------
with tab2:
    hasil = st.session_state["hasil"]
    if not hasil:
        with st.container(border=True):
            st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
            st.info("Silakan isi data dan klik **PREDIKSI SEKARANG** di Tab 1 terlebih dahulu.")
    else:
        d = hasil["input"]
        status = hasil["pred_stress"]
        c1, c2 = st.columns(2)

        with c1:
            with st.container(border=True):
                st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
                st.markdown("### 🏠 1. Lingkungan Kandang")
                if d["suhu_c"] > 28:
                    st.warning(f"**Suhu tinggi ({d['suhu_c']}°C):** Nyalakan kipas/blower & water misting secara berkala.")
                else:
                    st.success(f"**Suhu aman ({d['suhu_c']}°C):** Pertahankan sirkulasi udara kandang.")

                if d["kelembapan"] > 75:
                    st.warning(f"**Kelembapan tinggi ({d['kelembapan']}%):** Hindari misting berlebihan; buka ventilasi silang & nyalakan exhaust fan.")
                else:
                    st.success(f"**Kelembapan aman ({d['kelembapan']}%):** Kondisi kelembapan kandang dalam batas wajar.")

                if d["speed"] < 3.4:
                    st.warning(f"**Angin rendah ({d['speed']} mph):** Arahkan kipas sirkulasi langsung ke area istirahat sapi.")
                else:
                    st.success(f"**Kecepatan angin cukup ({d['speed']} mph):** Sirkulasi udara sudah baik.")

                if d["durasi_panas"] > 4:
                    st.warning(f"**Paparan panas lama ({d['durasi_panas']} jam):** Jalankan pendinginan pukul 10.00–16.00.")
                else:
                    st.success(f"**Durasi paparan panas aman ({d['durasi_panas']} jam):** Tetap pantau saat siang terik.")

            with st.container(border=True):
                st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
                st.markdown("### 🌾 3. Pakan")
                if status >= 1:
                    st.warning("Kurangi serat kasar siang hari, tambah konsentrat bernutrisi, geser jadwal makan ke pagi & sore.")
                else:
                    st.success("Pola pemberian pakan dapat dilanjutkan secara normal.")

        with c2:
            with st.container(border=True):
                st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
                st.markdown("### 💧 2. Air Minum")
                if d["suhu_c"] > 28 or d["thi"] >= 72 or d["air_liter"] < 60:
                    st.warning("Naikkan ketersediaan air dingin bersih (+20% volume) dan pastikan tempat minum tidak antre.")
                else:
                    st.success("Ketersediaan air minum sudah memadai.")

            with st.container(border=True):
                st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
                st.markdown("### 🩺 4. Kesehatan & Profil Sapi")
                ada_peringatan_kesehatan = False
                if d["dim"] <= 120 and status >= 1:
                    st.warning("**Awal–Puncak Laktasi:** Beri suplemen elektrolit/vitamin & cek suhu rektal rutin.")
                    ada_peringatan_kesehatan = True
                if d["bobot"] > 600 and d["thi"] >= 72:
                    st.warning("**Bobot Tinggi:** Pantau frekuensi napas; pindahkan ke area paling teduh jika terengah-engah.")
                    ada_peringatan_kesehatan = True
                if (d["umur"] < 2 or d["umur"] > 6) and status >= 1:
                    st.warning("**Umur Rentan:** Pisahkan dari kerumunan padat agar tidak berebut pakan/air.")
                    ada_peringatan_kesehatan = True
                if status == 2 and d["pakan_kg"] < 15 and hasil["selisih"] < -1.5:
                    st.error("**⚠️ Peringatan Penting:** Indikasi sapi sakit/stres berat, segera hubungi **dokter hewan**.")
                    ada_peringatan_kesehatan = True
                if not ada_peringatan_kesehatan:
                    st.success("Profil kesehatan sapi dalam kondisi baik dan tidak ada faktor risiko kritis.")

        st.write("")
        with st.container(border=True):
            st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
            st.subheader("💰 Estimasi Dampak Ekonomi Harian (Opsional)")
            harga = st.number_input("Harga Susu per kg/Liter (Rp)", min_value=0, value=7000, step=500)
            selisih_rp = hasil["selisih"] * harga

            if hasil["selisih"] < 0:
                st.metric(
                    "Estimasi Potensi Kerugian Harian",
                    f"- Rp {abs(selisih_rp):,.0f} / hari",
                    f"{hasil['selisih']:+.2f} kg susu vs suhu 22°C",
                    delta_color="inverse"
                )
            elif hasil["selisih"] > 0:
                st.metric(
                    "Estimasi Kenaikan Penghasilan Harian",
                    f"+ Rp {abs(selisih_rp):,.0f} / hari",
                    f"{hasil['selisih']:+.2f} kg susu vs suhu 22°C",
                    delta_color="normal"
                )
            else:
                st.metric("Estimasi Selisih Penghasilan Harian", "Rp 0 / hari", "Produksi stabil vs suhu 22°C")
            st.caption(f"Perhitungan: {abs(hasil['selisih']):.2f} kg × Rp {harga:,.0f}/kg = Rp {abs(selisih_rp):,.0f} / hari")

# ----------------- TAB 3 -----------------
with tab3:
    hasil = st.session_state["hasil"]
    with st.container(border=True):
        st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
        if not hasil:
            st.info("Jalankan prediksi di **Tab 1** terlebih dahulu untuk menampilkan simulasi *What-If*.")
        else:
            st.subheader("📉 Simulasi 'What-If': Suhu (18°C–40°C) vs Produksi Susu")
            reg_model = lgb_reg if hasil["model"] == "LightGBM" else xgb_reg
            suhu_range = list(range(18, 41))
            preds = []
            for s in suhu_range:
                tmp = hasil["input_df"].copy()
                tmp["temperature_C"] = float(s)
                tmp["Temperature"] = float(s) * 9 / 5 + 32
                tmp_thi = hitung_thi(float(s), hasil["input"]["kelembapan"])
                tmp["THI"] = tmp_thi
                preds.append(prediksi_susu_biologis(reg_model, tmp, tmp_thi))

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=suhu_range, y=preds, mode="lines+markers", name="Estimasi Produksi Susu (kg)"))
            fig.add_trace(go.Scatter(
                x=[hasil["input"]["suhu_c"]], y=[hasil["pred_milk"]],
                mode="markers", marker=dict(color="red", size=14),
                name="Posisi Saat Ini"
            ))
            fig.update_layout(
                xaxis_title="Suhu Udara (°C)",
                yaxis_title="Produksi Susu (kg/hari)",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF"
            )
            st.plotly_chart(fig, use_container_width=True)

    st.write("")
    with st.container(border=True):
        st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
        st.subheader("📊 Distribusi Dataset Asli (MmCows)")
        summary_df["Kategori"] = summary_df["stress_level"].map({0: "Normal", 1: "Waspada", 2: "Bahaya"})
        g1, g2 = st.columns(2)
        with g1:
            fig1 = px.bar(summary_df, x="Kategori", y="count", title="Jumlah Data per Kategori Stres Panas")
            fig1.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
            st.plotly_chart(fig1, use_container_width=True)
        with g2:
            fig2 = px.bar(summary_df, x="Kategori", y="mean", title="Rata-rata Produksi Susu (kg/hari)")
            fig2.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
            st.plotly_chart(fig2, use_container_width=True)

# ----------------- TAB 4 -----------------
with tab4:
    with st.container(border=True):
        st.markdown("<div class='glass-card'></div>", unsafe_allow_html=True)
        st.subheader("⚖️ Perbandingan Kinerja: XGBoost vs LightGBM")
        if os.path.exists("assets/model_comparison.png"):
            st.image("assets/model_comparison.png", caption="Perbandingan Akurasi Klasifikasi Stres Panas", width=550)
        st.table(pd.DataFrame(metrics).T)
        st.markdown(
            "- **XGBoost:** Membangun pohon secara *level-wise* (per kedalaman).\n"
            "- **LightGBM:** Membangun pohon secara *leaf-wise* (memecah daun dengan error terbesar) sehingga lebih cepat pada data besar."
        )