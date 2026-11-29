# Telco Customer Churn Analytics Dashboard

Dashboard interaktif berbasis **Python** dan **Streamlit** untuk menganalisis faktor penyebab berhenti berlangganan (*customer churn*), reduksi dimensi dengan **Principal Component Analysis (PCA)**, serta segmentasi pelanggan menggunakan **K-Means Clustering**.

🔗 **Live Dashboard:** [Klik di sini untuk membuka aplikasi Streamlit](https://rijalulsholeh.streamlit.app)

---

## Ringkasan Dataset & Metode Analisis
* **Dataset & Pembersihan Data:** Menggunakan dataset *Telco Customer Churn* (`7.043` observasi awal menjadi `7.032` observasi bersih setelah menghapus 11 data kosong pada kolom `TotalCharges`), dengan tingkat *churn* keseluruhan sebesar **26,58%**.
* **Filter Segmen Global & KPI Dinamis:** Seluruh metrik utama (*Total Pelanggan*, *Tingkat Churn*, *Rata-rata Tagihan Bulanan*, dan *Tenure*) beserta indikator selisih (*delta*) menyesuaikan secara *real-time* berdasarkan filter **Gender**, **Jenis Kontrak**, **Layanan Internet**, **Status Senior Citizen**, dan **Rentang Tenure**.
* **Eksplorasi & Perbandingan Kategori (EDA):** Visualisasi proporsi dan jumlah *churn* secara berdampingan antar-kategori (seperti perbandingan `Female` vs `Male`, jenis kontrak, dan layanan tambahan) dilengkapi tabel ringkasan metrik tiap kategori.
* **Principal Component Analysis (PCA):** Reduksi dimensi fitur numerik dan indikator layanan menjadi komponen utama (*PCA Biplot* dengan vektor *loading* serta *Scree Plot*). Pada 3 fitur numerik utama (`tenure`, `MonthlyCharges`, `TotalCharges`), **PC1 dan PC2 menjelaskan 98,02% total varians**.
* **K-Means Clustering:** Segmentasi pelanggan ke dalam $K$ klaster yang diproyeksikan ke ruang 2 dimensi (PC1 & PC2), dilengkapi evaluasi **Elbow Method**, **Silhouette Score**, dan tabel profil risiko *churn* tiap segmen.

## Temuan Utama (Key Insights)
* **Demografi Gender:** Proporsi pelanggan cukup seimbang antara `Female` (3.483 pelanggan, *churn* **26,96%**) dan `Male` (3.549 pelanggan, *churn* **26,20%**), menunjukkan perbedaan risiko *churn* antar-gender relatif kecil ($\pm 0,38\%$ dari rata-rata).
* **Faktor Pendorong Churn:** Berdasarkan kekuatan asosiasi statistik (*Cramér's V*), pendorong utama *churn* meliputi kontrak *Month-to-month* (**42,71%**), metode pembayaran *Electronic check* (**45,29%**), ketiadaan layanan *OnlineSecurity* (**41,78%**) maupun *TechSupport* (**41,65%**), layanan *Fiber optic* (**41,89%**), serta masa berlangganan (*tenure*) singkat (median **10 bulan** vs **38 bulan** pada pelanggan bertahan).
* **Profil Segmen ($K = 3$):** Klaster pelanggan baru dengan tagihan bulanan tinggi (*rata-rata tenure 13,3 bulan, tagihan $74,97*) mencatat tingkat *churn* tertinggi sebesar **47,17%**, jauh di atas klaster pelanggan loyal (*tenure 58,6 bulan*, *churn* **15,38%**).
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
