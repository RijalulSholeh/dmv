import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Telco Customer Churn Analytics",
    layout="wide"
)

# 2. Load & Pembersihan Data
@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})

    # Encoding indikator biner untuk PCA & Clustering
    df["MonthToMonth"] = (df["Contract"] == "Month-to-month").astype(int)
    df["FiberOptic"] = (df["InternetService"] == "Fiber optic").astype(int)
    df["Paperless"] = (df["PaperlessBilling"] == "Yes").astype(int)
    df["HasPartner"] = (df["Partner"] == "Yes").astype(int)
    df["HasDependents"] = (df["Dependents"] == "Yes").astype(int)
    return df

df = load_data()

# Baseline keseluruhan dataset untuk pembanding (delta)
BASE_COUNT = len(df)
BASE_CHURN = (df["Churn"] == "Yes").mean() * 100
BASE_MONTHLY = df["MonthlyCharges"].mean()
BASE_TENURE = df["tenure"].mean()

# 3. Sidebar Global Filter (Slicer)
st.sidebar.header("Filter Segmen Pelanggan")
st.sidebar.caption("Seluruh KPI, grafik, PCA, dan Clustering menyesuaikan pilihan filter di bawah ini.")

sel_gender = st.sidebar.multiselect(
    "Gender:",
    options=sorted(df["gender"].unique()),
    default=sorted(df["gender"].unique())
)

sel_contract = st.sidebar.multiselect(
    "Jenis Kontrak:",
    options=df["Contract"].unique().tolist(),
    default=df["Contract"].unique().tolist()
)

sel_internet = st.sidebar.multiselect(
    "Layanan Internet:",
    options=df["InternetService"].unique().tolist(),
    default=df["InternetService"].unique().tolist()
)

sel_senior = st.sidebar.multiselect(
    "Senior Citizen:",
    options=["No", "Yes"],
    default=["No", "Yes"]
)

tenure_range = st.sidebar.slider(
    "Rentang Tenure (Bulan):",
    min_value=int(df["tenure"].min()),
    max_value=int(df["tenure"].max()),
    value=(int(df["tenure"].min()), int(df["tenure"].max()))
)

# Terapkan filter global
df_filtered = df[
    (df["gender"].isin(sel_gender)) &
    (df["Contract"].isin(sel_contract)) &
    (df["InternetService"].isin(sel_internet)) &
    (df["SeniorCitizen"].isin(sel_senior)) &
    (df["tenure"].between(tenure_range[0], tenure_range[1]))
].copy()

# 4. Header & KPI Dinamis
st.title("Telco Customer Churn Analytics")
st.caption("Dashboard Interaktif Eksplorasi Data, Principal Component Analysis (PCA), dan K-Means Clustering")

if len(df_filtered) == 0:
    st.warning("Tidak ada data yang sesuai dengan kombinasi filter saat ini. Pilih minimal satu kategori pada setiap filter di sidebar.")
    st.stop()

cur_count = len(df_filtered)
cur_churn = (df_filtered["Churn"] == "Yes").mean() * 100
cur_monthly = df_filtered["MonthlyCharges"].mean()
cur_tenure = df_filtered["tenure"].mean()

is_full_data = (cur_count == BASE_COUNT)

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Total Pelanggan Terfilter",
    f"{cur_count:,}",
    delta=f"{cur_count / BASE_COUNT * 100:.1f}% dari total" if not is_full_data else "100% dataset",
    delta_color="off"
)
col2.metric(
    "Tingkat Churn",
    f"{cur_churn:.2f}%",
    delta=f"{cur_churn - BASE_CHURN:+.2f}% vs keseluruhan" if not is_full_data else None,
    delta_color="inverse"
)
col3.metric(
    "Rata-rata Tagihan Bulanan",
    f"${cur_monthly:.2f}",
    delta=f"${cur_monthly - BASE_MONTHLY:+.2f} vs keseluruhan" if not is_full_data else None
)
col4.metric(
    "Rata-rata Tenure",
    f"{cur_tenure:.1f} Bulan",
    delta=f"{cur_tenure - BASE_TENURE:+.1f} bln vs keseluruhan" if not is_full_data else None
)

st.divider()

FEATURE_MAP = {
    "Tenure (Bulan)": "tenure",
    "Monthly Charges ($)": "MonthlyCharges",
    "Total Charges ($)": "TotalCharges",
    "Kontrak Month-to-Month": "MonthToMonth",
    "Internet Fiber Optic": "FiberOptic",
    "Paperless Billing": "Paperless",
    "Memiliki Partner": "HasPartner",
    "Memiliki Dependents": "HasDependents",
}

# 5. Navigasi Tab Analisis
tab1, tab2, tab3 = st.tabs([
    "1. Eksplorasi & Perbandingan",
    "2. Analisis PCA",
    "3. K-Means Clustering"
])

# TAB 1: EKSPLORASI & PERBANDINGAN KATEGORI
with tab1:
    c_left, c_right = st.columns([1, 3])
    with c_left:
        cat_label = st.selectbox(
            "Variabel Pembanding:",
            [
                "gender",
                "Contract",
                "InternetService",
                "PaymentMethod",
                "TechSupport",
                "OnlineSecurity",
                "SeniorCitizen",
                "Partner",
                "Dependents"
            ],
            index=0
        )
        bar_mode = st.radio(
            "Mode Tampilan Grafik:",
            ["Proporsi (%)", "Jumlah Pelanggan"]
        )

    with c_right:
        grouped = df_filtered.groupby([cat_label, "Churn"]).size().reset_index(name="Count")
        if bar_mode == "Proporsi (%)":
            grouped["Value"] = grouped.groupby(cat_label)["Count"].transform(lambda x: x / x.sum() * 100)
            y_title = "Persentase (%)"
        else:
            grouped["Value"] = grouped["Count"]
            y_title = "Jumlah Pelanggan"

        fig_eda = px.bar(
            grouped,
            x=cat_label,
            y="Value",
            color="Churn",
            barmode="stack",
            text_auto=".1f" if bar_mode == "Proporsi (%)" else True,
            color_discrete_map={"No": "#2C3E50", "Yes": "#E74C3C"},
            labels={"Value": y_title, cat_label: cat_label},
            title=f"Perbandingan Status Churn Berdasarkan {cat_label}"
        )
        fig_eda.update_layout(template="plotly_white", height=400)
        st.plotly_chart(fig_eda, use_container_width=True)

    st.subheader(f"Ringkasan Perbandingan Metrik per Kategori ({cat_label})")
    comp_table = (
        df_filtered.groupby(cat_label)
        .agg(
            Jumlah_Pelanggan=("customerID", "count"),
            Proporsi_Pct=("customerID", lambda x: len(x) / len(df_filtered) * 100),
            Tingkat_Churn_Pct=("Churn", lambda x: (x == "Yes").mean() * 100),
            Rata2_Monthly_USD=("MonthlyCharges", "mean"),
            Rata2_Total_USD=("TotalCharges", "mean"),
            Rata2_Tenure_Bln=("tenure", "mean")
        )
        .round(2)
        .reset_index()
    )
    st.dataframe(comp_table, use_container_width=True, hide_index=True)

# TAB 2: PRINCIPAL COMPONENT ANALYSIS (PCA)
with tab2:
    p_side, p_main = st.columns([1, 3])
    with p_side:
        selected_pca_labels = st.multiselect(
            "Variabel Input PCA (Min. 3):",
            options=list(FEATURE_MAP.keys()),
            default=[
                "Tenure (Bulan)",
                "Monthly Charges ($)",
                "Total Charges ($)",
                "Kontrak Month-to-Month",
                "Internet Fiber Optic"
            ]
        )
        show_loadings = st.checkbox("Tampilkan Vektor Loading", value=True)

    with p_main:
        if len(df_filtered) < 10:
            st.warning("Jumlah data terfilter terlalu sedikit (< 10 baris) untuk menjalankan PCA.")
        elif len(selected_pca_labels) < 3:
            st.warning("Pilih minimal 3 variabel untuk menjalankan analisis PCA.")
        else:
            pca_cols = [FEATURE_MAP[lbl] for lbl in selected_pca_labels]
            # Hapus kolom dengan varians nol akibat filter tunggal (misal hanya Month-to-month)
            valid_pca_cols = [c for c in pca_cols if df_filtered[c].std() > 0]

            if len(valid_pca_cols) < 3:
                st.warning("Minimal 3 variabel harus memiliki variasi nilai pada segmen terfilter ini. Tambahkan variabel lain atau perluas filter di sidebar.")
            else:
                X_scaled = StandardScaler().fit_transform(df_filtered[valid_pca_cols])
                pca = PCA(n_components=len(valid_pca_cols))
                scores = pca.fit_transform(X_scaled)
                var_exp = pca.explained_variance_ratio_ * 100

                chart_col1, chart_col2 = st.columns([1.3, 1])

                with chart_col1:
                    score_df = pd.DataFrame({
                        "PC1": scores[:, 0],
                        "PC2": scores[:, 1],
                        "Churn": df_filtered["Churn"].values
                    })
                    fig_biplot = px.scatter(
                        score_df,
                        x="PC1",
                        y="PC2",
                        color="Churn",
                        opacity=0.45,
                        color_discrete_map={"No": "#2980B9", "Yes": "#E74C3C"},
                        labels={
                            "PC1": f"PC1 ({var_exp[0]:.2f}%)",
                            "PC2": f"PC2 ({var_exp[1]:.2f}%)"
                        },
                        title="PCA Biplot (PC1 vs PC2)"
                    )

                    if show_loadings:
                        loadings = pca.components_.T[:, :2]
                        denom_x = max(loadings[:, 0].max() - loadings[:, 0].min(), 1e-6)
                        denom_y = max(loadings[:, 1].max() - loadings[:, 1].min(), 1e-6)
                        scale_factor = min(
                            (score_df["PC1"].max() - score_df["PC1"].min()) / denom_x,
                            (score_df["PC2"].max() - score_df["PC2"].min()) / denom_y
                        ) * 0.65

                        for i, var_name in enumerate(valid_pca_cols):
                            x_end = loadings[i, 0] * scale_factor
                            y_end = loadings[i, 1] * scale_factor
                            fig_biplot.add_annotation(
                                x=x_end, y=y_end, ax=0, ay=0,
                                xref="x", yref="y", axref="x", ayref="y",
                                showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
                                arrowcolor="#111111"
                            )
                            fig_biplot.add_annotation(
                                x=x_end * 1.12, y=y_end * 1.12,
                                text=f"<b>{var_name}</b>",
                                showarrow=False,
                                font=dict(color="#111111", size=11)
                            )

                    fig_biplot.update_layout(template="plotly_white", height=420)
                    st.plotly_chart(fig_biplot, use_container_width=True)

                with chart_col2:
                    pc_names = [f"PC{i+1}" for i in range(len(var_exp))]
                    cum_var = np.cumsum(var_exp)
                    fig_scree = go.Figure()
                    fig_scree.add_bar(x=pc_names, y=var_exp, name="Individual (%)", marker_color="#18BC9C")
                    fig_scree.add_scatter(
                        x=pc_names, y=cum_var, mode="lines+markers",
                        name="Kumulatif (%)", line=dict(color="#2C3E50", width=2)
                    )
                    fig_scree.update_layout(
                        title="Scree Plot (Varians Dijelaskan)",
                        yaxis_title="Persentase Varians (%)",
                        yaxis_range=[0, 108],
                        template="plotly_white",
                        height=420,
                        legend=dict(orientation="h", y=1.12)
                    )
                    st.plotly_chart(fig_scree, use_container_width=True)

                st.subheader("Matriks Loading Komponen Utama")
                loading_df = pd.DataFrame(
                    pca.components_.T,
                    index=valid_pca_cols,
                    columns=pc_names
                ).round(4)
                st.dataframe(loading_df, use_container_width=True)

# TAB 3: K-MEANS CLUSTERING
with tab3:
    k_side, k_main = st.columns([1, 3])
    with k_side:
        k_val = st.slider("Jumlah Klaster (K):", min_value=2, max_value=6, value=3, step=1)
        selected_clust_labels = st.multiselect(
            "Variabel Pembentuk Klaster (Min. 2):",
            options=list(FEATURE_MAP.keys()),
            default=["Tenure (Bulan)", "Monthly Charges ($)", "Total Charges ($)"]
        )
        st.info("Visualisasi 2D memproyeksikan hasil klaster ke ruang PC1 dan PC2.")

    with k_main:
        if len(df_filtered) < 10:
            st.warning("Jumlah data terfilter terlalu sedikit (< 10 baris) untuk menjalankan Clustering.")
        elif len(selected_clust_labels) < 2:
            st.warning("Pilih minimal 2 variabel untuk menjalankan K-Means Clustering.")
        else:
            clust_cols = [FEATURE_MAP[lbl] for lbl in selected_clust_labels]
            valid_clust_cols = [c for c in clust_cols if df_filtered[c].std() > 0]

            if len(valid_clust_cols) < 2:
                st.warning("Minimal 2 variabel harus memiliki variasi nilai pada segmen terfilter ini.")
            else:
                X_clust = StandardScaler().fit_transform(df_filtered[valid_clust_cols])

                km = KMeans(n_clusters=k_val, random_state=42, n_init=10)
                clusters = km.fit_predict(X_clust)
                sil_score = silhouette_score(X_clust, clusters)

                pca_2d = PCA(n_components=2).fit_transform(X_clust)
                clust_plot_df = pd.DataFrame({
                    "PC1": pca_2d[:, 0],
                    "PC2": pca_2d[:, 1],
                    "Cluster": [f"Cluster {c+1}" for c in clusters]
                })

                c_chart1, c_chart2 = st.columns([1.3, 1])

                with c_chart1:
                    fig_clust = px.scatter(
                        clust_plot_df,
                        x="PC1",
                        y="PC2",
                        color="Cluster",
                        opacity=0.55,
                        title=f"Sebaran Klaster Pelanggan (K={k_val} | Silhouette = {sil_score:.3f})"
                    )
                    fig_clust.update_layout(template="plotly_white", height=400)
                    st.plotly_chart(fig_clust, use_container_width=True)

                with c_chart2:
                    max_k = min(7, len(df_filtered))
                    k_range = list(range(1, max_k))
                    inertias = [
                        KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_clust).inertia_
                        for k in k_range
                    ]
                    fig_elbow = px.line(
                        x=k_range,
                        y=inertias,
                        markers=True,
                        labels={"x": "Jumlah Klaster (K)", "y": "Inertia (WCSS)"},
                        title="Elbow Method (Evaluasi Optimal K)"
                    )
                    fig_elbow.update_traces(line_color="#2C3E50", marker=dict(color="#E74C3C", size=8))
                    fig_elbow.update_layout(template="plotly_white", height=400)
                    st.plotly_chart(fig_elbow, use_container_width=True)

                st.subheader("Profil Karakteristik & Risiko Churn Tiap Klaster")
                df_summary = df_filtered.copy()
                df_summary["Cluster"] = [f"Cluster {c+1}" for c in clusters]
                summary_table = (
                    df_summary.groupby("Cluster")
                    .agg(
                        Jumlah_Pelanggan=("customerID", "count"),
                        Rata2_Tenure_Bln=("tenure", "mean"),
                        Rata2_Monthly_USD=("MonthlyCharges", "mean"),
                        Rata2_Total_USD=("TotalCharges", "mean"),
                        Churn_Rate_Pct=("Churn", lambda x: (x == "Yes").mean() * 100)
                    )
                    .reset_index()
                )
                summary_table["Proporsi_Pct"] = summary_table["Jumlah_Pelanggan"] / len(df_filtered) * 100
                summary_table = summary_table[[
                    "Cluster", "Jumlah_Pelanggan", "Proporsi_Pct",
                    "Rata2_Tenure_Bln", "Rata2_Monthly_USD", "Rata2_Total_USD", "Churn_Rate_Pct"
                ]].round(2)

                st.dataframe(summary_table, use_container_width=True, hide_index=True)
