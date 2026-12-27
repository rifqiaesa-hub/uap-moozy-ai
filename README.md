# 🐄 Moozy AI: Sistem Monitoring Stres Panas, Kesehatan, dan Prediksi Produksi Susu Sapi Perah

## a. Deskripsi Proyek
Proyek **Moozy AI** dikembangkan untuk memenuhi Ujian Akhir Praktikum (UAP) Pembelajaran Mesin. Aplikasi berbasis web ini dibuat sebagai alat bantu pemantauan kandang pintar (*smart dairy farming*) untuk memprediksi **risiko stres panas** dan **estimasi produksi susu harian** sekaligus **rekomendasi penanganan** sapi perah secara otomatis.

Sistem ini bekerja dengan menganalisis berbagai data penting, mulai dari kondisi **lingkungan kandang** (suhu, kelembapan, kecepatan angin, dan lama paparan panas), **profil sapi** (umur, bobot badan, dan masa laktasi), hingga **asupan pakan dan air minum**. Dari data tersebut, aplikasi memanfaatkan dua algoritma *Machine Learning*, yaitu **XGBoost** dan **Random Fores**, untuk memberikan hasil prediksi yang cepat dan akurat.

Selain menampilkan status kondisi sapi (Normal, Waspada, atau Bahaya) dan perkiraan jumlah susu yang dihasilkan, Moozy AI juga dilengkapi beberapa fitur pendukung yang mudah digunakan oleh peternak maupun pengelola kandang:
- **Kalkulator THI Otomatis:** Menghitung indeks kenyamanan suhu dan kelembapan kandang secara instan.
- **Rekomendasi Penanganan Otomatis:** Memberikan saran praktis terkait pengaturan suhu/ventilasi kandang, jadwal pakan, kebutuhan air minum, serta peringatan dini risiko kesehatan sapi.
- **Simulasi *What-If* Interaktif:** Memungkinkan pengguna melihat seberapa besar pengaruh perubahan suhu udara terhadap naik-turunnya produksi susu melalui grafik yang jelas.
- **Perbandingan Model:** Menampilkan perbandingan kinerja antara XGBoost dan Random Fores secara transparan agar pengguna dapat memilih model terbaik.

Dengan adanya Moozy AI, diharapkan pemantauan kondisi sapi perah menjadi lebih praktis, membantu mencegah penurunan produksi susu akibat stres panas, serta memudahkan pengambilan keputusan sehari-hari di peternakan.

**Sumber Dataset:** [MmCows: Dairy Cows Dataset - Kaggle](https://www.kaggle.com/datasets/hienvuvg/mmcows)

## b. Langkah-langkah Instalasi
1. Clone repositori:
   ```bash
   git clone [https://github.com/rifqiaesa-hub/uap-moozy-ai.git](https://github.com/rifqiaesa-hub/uap-moozy-ai.git)
   cd uap-moozy-ai
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```

## c. Deskripsi Model
Proyek ini membandingkan dua model pada data tabular:
- **XGBoost (Extreme Gradient Boosting):** Menumbuhkan pohon keputusan secara *level-wise* (per tingkat kedalaman).
- **Random Forest :** Membangun banyak pohon keputusan secara paralel (bagging) lalu mengambil hasil voting mayoritas (klasifikasi) atau rata-rata (regresi) sehingga stabil dan tahan terhadap overfitting.

## d. Hasil dan Analisis
| Model | Accuracy (%) | F1-Score (%) | RMSE | R² |

| XGBoost | 0.9998 | 0.9998 | 0.0411 | 1.0000 |

| Random Forest | 1.0000 | 1.0000 | 1.2536 | 0.9590 |

## e. Tautan Demo Langsung
- Aplikasi Web (Streamlit Cloud): 
