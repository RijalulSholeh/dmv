import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go

# 1. Konfigurasi Halaman (Clean & Minimalist)
st.set_page_config(
    page_title="Telco Customer Churn Analytics",
    layout="wide"
)

st.title("Telco Customer Churn Analytics")
st.caption("Dashboard Eksplorasi Data, Principal Component Analysis (PCA), dan K-Means Clustering")

# 2. Load & Pembersihan Data
@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})

    # Encoding variabel kategorik utama ke numerik untuk opsi PCA & Clustering
    df["MonthToMonth"] = (df["Contract"] == "Month-to-month").astype(int)
    df["FiberOptic"] = (df["InternetService"] == "Fiber optic").astype(int)
    df["Paperless"] = (df["PaperlessBilling"] == "Yes").astype(int)
    df["HasPartner"] = (df["Partner"] == "Yes").astype(int)
    df["HasDependents"] = (df["Dependents"] == "Yes").astype(int)
    return df

df = load_data()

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

# 3. Ringkasan KPI Utama
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Pelanggan Bersih", f"{len(df):,}")
col2.metric("Tingkat Churn", f"{(df['Churn'] == 'Yes').mean() * 100:.2f}%")
col3.metric("Rata-rata Tagihan Bulanan", f"${df['MonthlyCharges'].mean():.2f}")
col4.metric("Rata-rata Tenure", f"{df['tenure'].mean():.1f} Bulan")

st.divider()

# 4. Navigasi Tab Analisis
tab1, tab2, tab3 = st.tabs([
    "1. Eksplorasi & Churn",
    "2. Analisis PCA",
    "3. K-Means Clustering"
])

# ==========================================
# TAB 1: EKSPLORASI DATA (EDA)
# ==========================================
with tab1:
    c_left, c_right = st.columns([1, 3])
    with c_left:
        cat_label = st.selectbox(
            "Pilih Variabel Kategori:",
            ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]
        )
        bar_mode = st.radio(
            "Mode Tampilan:",
            ["Proporsi (%)", "Jumlah Pelanggan"]
        )

    with c_right:
        grouped = df.groupby([cat_label, "Churn"]).size().reset_index(name="Count")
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
            color_discrete_map={"No": "#2C3E50", "Yes": "#E74C3C"},
            labels={"Value": y_title, cat_label: cat_label},
            title=f"Distribusi Churn Berdasarkan {cat_label}"
        )
        fig_eda.update_layout(template="plotly_white", height=420)
        st.plotly_chart(fig_eda, use_container_width=True)

# ==========================================
# TAB 2: PRINCIPAL COMPONENT ANALYSIS (PCA)
# ==========================================
with tab2:
    p_side, p_main = st.columns([1, 3])
    with p_side:
        selected_pca_labels = st.multiselect(
            "Pilih Variabel Input PCA (Min. 3):",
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
        if len(selected_pca_labels) < 3:
            st.warning("Pilih minimal 3 variabel untuk menjalankan analisis PCA.")
        else:
            pca_cols = [FEATURE_MAP[lbl] for lbl in selected_pca_labels]
            X_scaled = StandardScaler().fit_transform(df[pca_cols])

            pca = PCA(n_components=len(pca_cols))
            scores = pca.fit_transform(X_scaled)
            var_exp = pca.explained_variance_ratio_ * 100

            chart_col1, chart_col2 = st.columns([1.3, 1])

            # Biplot PC1 vs PC2
            with chart_col1:
                score_df = pd.DataFrame({
                    "PC1": scores[:, 0],
                    "PC2": scores[:, 1],
                    "Churn": df["Churn"].values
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
                    scale_factor = min(
                        (score_df["PC1"].max() - score_df["PC1"].min()) / (loadings[:, 0].max() - loadings[:, 0].min()),
                        (score_df["PC2"].max() - score_df["PC2"].min()) / (loadings[:, 1].max() - loadings[:, 1].min())
                    ) * 0.65

                    for i, var_name in enumerate(pca_cols):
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

                fig_biplot.update_layout(template="plotly_white", height=430)
                st.plotly_chart(fig_biplot, use_container_width=True)

            # Scree Plot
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
                    height=430,
                    legend=dict(orientation="h", y=1.12)
                )
                st.plotly_chart(fig_scree, use_container_width=True)

            st.subheader("Matriks Loading Komponen Utama")
            loading_df = pd.DataFrame(
                pca.components_.T,
                index=pca_cols,
                columns=pc_names
            ).round(4)
            st.dataframe(loading_df, use_container_width=True)

# ==========================================
# TAB 3: K-MEANS CLUSTERING
# ==========================================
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
        if len(selected_clust_labels) < 2:
            st.warning("Pilih minimal 2 variabel untuk menjalankan K-Means Clustering.")
        else:
            clust_cols = [FEATURE_MAP[lbl] for lbl in selected_clust_labels]
            X_clust = StandardScaler().fit_transform(df[clust_cols])

            km = KMeans(n_clusters=k_val, random_state=42, n_init=10)
            clusters = km.fit_predict(X_clust)
            sil_score = silhouette_score(X_clust, clusters)

            # Proyeksi PCA 2D untuk Visualisasi Klaster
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
                fig_clust.update_layout(template="plotly_white", height=410)
                st.plotly_chart(fig_clust, use_container_width=True)

            with c_chart2:
                k_range = list(range(1, 7))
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
                fig_elbow.update_layout(template="plotly_white", height=410)
                st.plotly_chart(fig_elbow, use_container_width=True)

            st.subheader("Profil Karakteristik & Risiko Churn Tiap Klaster")
            df_summary = df.copy()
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
            summary_table["Proporsi_Pct"] = summary_table["Jumlah_Pelanggan"] / len(df) * 100
            summary_table = summary_table[[
                "Cluster", "Jumlah_Pelanggan", "Proporsi_Pct",
                "Rata2_Tenure_Bln", "Rata2_Monthly_USD", "Rata2_Total_USD", "Churn_Rate_Pct"
            ]].round(2)

            st.dataframe(summary_table, use_container_width=True, hide_index=True)
            