# Telco Customer Churn Analytics Dashboard

Dashboard interaktif berbasis **Python** dan **Streamlit** untuk menganalisis faktor penyebab berhenti berlangganan (*customer churn*), reduksi dimensi dengan **Principal Component Analysis (PCA)**, serta segmentasi pelanggan menggunakan **K-Means Clustering**.

🔗 **Live Dashboard:** [Klik di sini untuk membuka aplikasi Streamlit](https://rijalulsholeh.streamlit.app)

---

## Ringkasan Dataset & Metode Analisis
* **Dataset:** Telco Customer Churn (`7.043` observasi awal, `7.032` observasi bersih setelah menangani nilai kosong pada `TotalCharges`).
* **Exploratory Data Analysis (EDA):** Analisis proporsi dan jumlah *churn* berdasarkan jenis kontrak, layanan internet, metode pembayaran, serta layanan tambahan.
* **Principal Component Analysis (PCA):** Reduksi dimensi fitur numerik dan indikator layanan menjadi komponen utama (*Biplot* & *Scree Plot*). Pada 3 fitur numerik utama (`tenure`, `MonthlyCharges`, `TotalCharges`), **PC1 dan PC2 menjelaskan 98,02% total varians**.
* **K-Means Clustering:** Segmentasi pelanggan ke dalam $K$ klaster beserta evaluasi *Elbow Method*, *Silhouette Score*, dan tingkat risiko *churn* tiap segmen.

---

## Struktur Repositori
* `app.py` — Kode utama antarmuka dan pemodelan dashboard Streamlit.
* `requirements.txt` — Daftar pustaka Python (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `plotly`).
* `WA_Fn-UseC_-Telco-Customer-Churn.csv` — Dataset mentah Telco Customer Churn.

---

## Cara Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py