import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score, roc_auc_score
import plotly.express as px
import plotly.graph_objects as go

# Konfigurasi Halaman
st.set_page_config(
    page_title="Telco Churn Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Palet 2 Warna Kalem (Steel Blue & Muted Coral)
COLOR_RETAINED = "#4C78A8"
COLOR_CHURNED = "#D15B56"
PALETTE_CLUSTER = ["#4C78A8", "#D15B56", "#6BAED6", "#E68A7E", "#8C969E", "#5B8E7D"]

# CSS Ringan untuk Hero Banner
st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(90deg, rgba(76, 120, 168, 0.25) 0%, rgba(22, 27, 34, 0.9) 100%);
        border: 1px solid rgba(76, 120, 168, 0.35);
        border-radius: 10px;
        padding: 16px 22px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F0F6FC;
        margin: 0 0 4px 0;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #9BA3B0;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# Load & Pembersihan Data
@st.cache_data
def load_and_clean(file_source):
    df = pd.read_csv(file_source)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    df["Churn_bin"] = (df["Churn"] == "Yes").astype(int)

    # Encoding indikator utama untuk PCA & Clustering
    df["MonthToMonth"] = (df["Contract"] == "Month-to-month").astype(int)
    df["FiberOptic"] = (df["InternetService"] == "Fiber optic").astype(int)
    df["ElectronicCheck"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["NoOnlineSecurity"] = (df["OnlineSecurity"] == "No").astype(int)
    df["NoTechSupport"] = (df["TechSupport"] == "No").astype(int)
    df["Paperless"] = (df["PaperlessBilling"] == "Yes").astype(int)
    return df

# Model Prediksi Ringan untuk Simulator What-If
@st.cache_resource
def train_simulator_model(df_full):
    sim_cols = [
        "tenure", "MonthlyCharges", "Contract", "InternetService",
        "OnlineSecurity", "TechSupport", "PaymentMethod"
    ]
    X = pd.get_dummies(df_full[sim_cols], drop_first=False)
    y = df_full["Churn_bin"]
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
    return model, X.columns.tolist(), auc

# Sidebar: Branding, Upload Opsional, Navigasi, dan Filter Rapi
with st.sidebar:
    st.markdown("## Telco Churn")
    uploaded_file = st.file_uploader(
        "Upload dataset (opsional)",
        type=["csv"],
        help="Gunakan file CSV Telco Churn lain jika ingin mengganti dataset bawaan."
    )

    data_source = uploaded_file if uploaded_file is not None else "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = load_and_clean(data_source)

    st.divider()
    page = st.radio(
        "Navigasi",
        [
            "Overview",
            "EDA",
            "PCA",
            "K-Means",
            "Simulasi Churn"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("### Filters")

    if "filter_reset_key" not in st.session_state:
        st.session_state.filter_reset_key = 0

    rk = st.session_state.filter_reset_key

    with st.expander("Segmen & Layanan", expanded=True):
        sel_contract = st.selectbox(
            "Jenis Kontrak",
            ["Semua Kontrak"] + df["Contract"].unique().tolist(),
            key=f"contract_{rk}"
        )
        sel_internet = st.selectbox(
            "Layanan Internet",
            ["Semua Layanan"] + df["InternetService"].unique().tolist(),
            key=f"internet_{rk}"
        )
        sel_gender = st.selectbox(
            "Gender",
            ["Semua Gender", "Female", "Male"],
            key=f"gender_{rk}"
        )
        tenure_range = st.slider(
            "Rentang Tenure (Bulan)",
            min_value=int(df["tenure"].min()),
            max_value=int(df["tenure"].max()),
            value=(int(df["tenure"].min()), int(df["tenure"].max())),
            key=f"tenure_{rk}"
        )

    if st.button("Reset Filter", use_container_width=True):
        st.session_state.filter_reset_key += 1
        st.rerun()

# Terapkan Filter Global
df_filtered = df.copy()
if sel_contract != "Semua Kontrak":
    df_filtered = df_filtered[df_filtered["Contract"] == sel_contract]
if sel_internet != "Semua Layanan":
    df_filtered = df_filtered[df_filtered["InternetService"] == sel_internet]
if sel_gender != "Semua Gender":
    df_filtered = df_filtered[df_filtered["gender"] == sel_gender]
df_filtered = df_filtered[df_filtered["tenure"].between(tenure_range[0], tenure_range[1])]

# Hero Banner di Bagian Atas
st.markdown(f"""
<div class="hero-banner">
    <p class="hero-title">Telco Customer Churn Analytics</p>
    <p class="hero-subtitle">Siapa yang berhenti berlangganan, apa pemicunya, dan segmen mana yang paling berisiko — analisis interaktif {len(df):,} pelanggan</p>
</div>
""", unsafe_allow_html=True)

if len(df_filtered) == 0:
    st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Klik tombol **Reset Filter** di sidebar.")
    st.stop()

# 6 Kartu KPI Berbingkai
total_cust = len(df_filtered)
churned_cust = int(df_filtered["Churn_bin"].sum())
churn_rate = (churned_cust / total_cust) * 100
avg_monthly = df_filtered["MonthlyCharges"].mean()
avg_tenure = df_filtered["tenure"].mean()

total_rev = df_filtered["MonthlyCharges"].sum()
rev_lost = df_filtered.loc[df_filtered["Churn_bin"] == 1, "MonthlyCharges"].sum()
rev_risk_pct = (rev_lost / total_rev * 100) if total_rev > 0 else 0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Customers", f"{total_cust:,}", border=True)
k2.metric("Churn Rate", f"{churn_rate:.1f}%", border=True)
k3.metric("Churned Cust.", f"{churned_cust:,}", border=True)
k4.metric("Avg Monthly", f"${avg_monthly:.2f}", border=True)
k5.metric("Avg Tenure", f"{avg_tenure:.1f} mo", border=True)
k6.metric("Revenue at Risk", f"{rev_risk_pct:.1f}%", help=f"${rev_lost:,.0f}/bulan hilang dari total ${total_rev:,.0f}/bulan", border=True)

st.write("")

# Helper Layout Grafik Plotly Bersih
def apply_clean_layout(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        font=dict(color="#E6EDF3", size=12)
    )
    return fig

FEATURE_MAP = {
    "Tenure (Bulan)": "tenure",
    "Monthly Charges ($)": "MonthlyCharges",
    "Total Charges ($)": "TotalCharges",
    "Kontrak Month-to-Month": "MonthToMonth",
    "Internet Fiber Optic": "FiberOptic",
    "Bayar Electronic Check": "ElectronicCheck",
    "Tanpa Online Security": "NoOnlineSecurity",
    "Tanpa Tech Support": "NoTechSupport",
}

PRESET_FEATURES = {
    "Numerik Utama (3)": [
        "Tenure (Bulan)", "Monthly Charges ($)", "Total Charges ($)"
    ],
    "Top Pendorong Churn (6)": [
        "Tenure (Bulan)", "Monthly Charges ($)", "Total Charges ($)",
        "Kontrak Month-to-Month", "Internet Fiber Optic", "Bayar Electronic Check"
    ],
    "Semua Fitur (8)": list(FEATURE_MAP.keys()),
}

# Helper Pemilih Fitur 1-Klik (Preset + Pill Toggles Tanpa Dropdown Menggantung)
def render_feature_selector(prefix, default_preset="Top Pendorong Churn (6)"):
    pills_key = f"{prefix}_pills"
    preset_key = f"{prefix}_preset"

    if pills_key not in st.session_state:
        st.session_state[pills_key] = PRESET_FEATURES[default_preset].copy()

    current_set = set(st.session_state[pills_key] or [])
    matched_preset = "Custom"
    for p_name, p_list in PRESET_FEATURES.items():
        if current_set == set(p_list):
            matched_preset = p_name
            break
    st.session_state[preset_key] = matched_preset

    def apply_preset():
        chosen = st.session_state[preset_key]
        if chosen in PRESET_FEATURES:
            st.session_state[pills_key] = PRESET_FEATURES[chosen].copy()

    top_l, top_r = st.columns([3, 1])
    top_l.segmented_control(
        "Preset Paket Fitur:",
        options=["Numerik Utama (3)", "Top Pendorong Churn (6)", "Semua Fitur (8)", "Custom"],
        key=preset_key,
        on_change=apply_preset
    )
    top_r.markdown(
        f"<div style='text-align:right; padding-top:28px; color:#9BA3B0; font-size:0.9rem;'>"
        f"Terpilih: <b>{len(st.session_state[pills_key] or [])}</b> dari {len(FEATURE_MAP)} fitur</div>",
        unsafe_allow_html=True
    )

    selected = st.pills(
        "Klik fitur untuk mengaktifkan atau menonaktifkan:",
        options=list(FEATURE_MAP.keys()),
        selection_mode="multi",
        key=pills_key
    )
    return selected or []

# HALAMAN: OVERVIEW
if page == "Overview":
    c1, c2 = st.columns([1, 1.35])

    with c1:
        with st.container(border=True):
            st.subheader("Churn Distribution")
            retained_cust = total_cust - churned_cust
            fig_donut = go.Figure(data=[go.Pie(
                labels=["Retained", "Churned"],
                values=[retained_cust, churned_cust],
                hole=0.58,
                marker=dict(colors=[COLOR_RETAINED, COLOR_CHURNED]),
                textinfo="label+percent",
                textfont=dict(size=13, color="#F0F6FC"),
                hovertemplate="%{label}: %{value:,} pelanggan (%{percent})<extra></extra>"
            )])
            fig_donut.update_layout(showlegend=False)
            apply_clean_layout(fig_donut, height=350)
            st.plotly_chart(fig_donut, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.subheader("Customers by Contract Type")
            contract_df = (
                df_filtered.groupby(["Contract", "Churn"])
                .size()
                .reset_index(name="Customers")
            )
            contract_df["Status"] = contract_df["Churn"].map({"No": "Retained", "Yes": "Churned"})
            fig_bar = px.bar(
                contract_df,
                x="Contract",
                y="Customers",
                color="Status",
                barmode="stack",
                color_discrete_map={"Retained": COLOR_RETAINED, "Churned": COLOR_CHURNED},
                category_orders={"Contract": ["Month-to-month", "One year", "Two year"]}
            )
            fig_bar.update_layout(xaxis_title="", legend_title="")
            apply_clean_layout(fig_bar, height=350)
            st.plotly_chart(fig_bar, use_container_width=True)

    with st.container(border=True):
        st.subheader("Ringkasan Eksekutif Segmen Terpilih")
        col_i1, col_i2, col_i3 = st.columns(3)
        col_i1.info(f"**Dampak Finansial:** Sebanyak **{churned_cust:,} pelanggan** yang berhenti menyumbang **${rev_lost:,.0f}/bulan** ({rev_risk_pct:.1f}% dari total pendapatan bulanan segmen ini).")
        med_churn_tenure = df_filtered.loc[df_filtered["Churn_bin"] == 1, "tenure"].median() if churned_cust > 0 else 0
        med_ret_tenure = df_filtered.loc[df_filtered["Churn_bin"] == 0, "tenure"].median() if (total_cust - churned_cust) > 0 else 0
        col_i2.info(f"**Pola Masa Langganan:** Median *tenure* pelanggan *churn* hanya **{med_churn_tenure:.0f} bulan**, jauh lebih singkat dibanding pelanggan bertahan (**{med_ret_tenure:.0f} bulan**).")
        col_i3.info("**Fokus Retensi:** Pelanggan dengan kontrak *Month-to-month*, metode *Electronic check*, dan tanpa *OnlineSecurity* memiliki risiko keluar tertinggi.")

# HALAMAN: EDA
elif page == "EDA":
    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        with st.container(border=True):
            st.subheader("Perbandingan Kategori Pelanggan")
            ctrl1, ctrl2 = st.columns([1.2, 1])
            cat_var = ctrl1.selectbox(
                "Pilih Variabel Pembanding:",
                [
                    "Contract", "PaymentMethod", "OnlineSecurity", "TechSupport",
                    "InternetService", "PaperlessBilling", "Dependents",
                    "SeniorCitizen", "Partner", "gender"
                ]
            )
            view_mode = ctrl2.radio("Skala Grafik:", ["Proporsi (%)", "Jumlah"], horizontal=True)

            comp_grp = df_filtered.groupby([cat_var, "Churn"]).size().reset_index(name="Count")
            comp_grp["Status"] = comp_grp["Churn"].map({"No": "Retained", "Yes": "Churned"})
            if view_mode == "Proporsi (%)":
                comp_grp["Value"] = comp_grp.groupby(cat_var)["Count"].transform(lambda x: x / x.sum() * 100)
                y_lbl = "Persentase (%)"
            else:
                comp_grp["Value"] = comp_grp["Count"]
                y_lbl = "Jumlah Pelanggan"

            fig_comp = px.bar(
                comp_grp,
                x=cat_var,
                y="Value",
                color="Status",
                barmode="stack",
                text_auto=".1f" if view_mode == "Proporsi (%)" else True,
                color_discrete_map={"Retained": COLOR_RETAINED, "Churned": COLOR_CHURNED},
                labels={"Value": y_lbl, cat_var: ""}
            )
            fig_comp.update_layout(legend_title="")
            apply_clean_layout(fig_comp, height=370)
            st.plotly_chart(fig_comp, use_container_width=True)

    with right_col:
        with st.container(border=True):
            st.subheader("Kekuatan Pengaruh Variabel (Cramér's V)")
            cat_candidates = [
                "Contract", "OnlineSecurity", "TechSupport", "InternetService",
                "PaymentMethod", "OnlineBackup", "DeviceProtection",
                "PaperlessBilling", "Dependents", "SeniorCitizen", "Partner", "gender"
            ]
            assoc_rows = []
            for c in cat_candidates:
                if df_filtered[c].nunique() > 1 and df_filtered["Churn"].nunique() > 1:
                    ct = pd.crosstab(df_filtered[c], df_filtered["Churn"])
                    chi2, _, _, _ = chi2_contingency(ct)
                    n = ct.sum().sum()
                    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
                    assoc_rows.append({"Variabel": c, "Cramers_V": round(v, 3)})

            if assoc_rows:
                assoc_df = pd.DataFrame(assoc_rows).sort_values("Cramers_V", ascending=True)
                fig_v = px.bar(
                    assoc_df,
                    x="Cramers_V",
                    y="Variabel",
                    orientation="h",
                    text="Cramers_V",
                    color_discrete_sequence=[COLOR_RETAINED]
                )
                fig_v.update_traces(textposition="outside")
                fig_v.update_layout(xaxis_title="Asosiasi dengan Churn (0 = Lemah, 1 = Kuat)", yaxis_title="")
                apply_clean_layout(fig_v, height=435)
                st.plotly_chart(fig_v, use_container_width=True)
            else:
                st.info("Perluas filter untuk melihat perbandingan asosiasi antar-variabel.")

    with st.container(border=True):
        st.subheader(f"Tabel Detail Metrik per Kategori ({cat_var})")
        tbl = (
            df_filtered.groupby(cat_var)
            .agg(
                Pelanggan=("customerID", "count"),
                Proporsi_Pct=("customerID", lambda x: len(x) / len(df_filtered) * 100),
                Churn_Rate_Pct=("Churn_bin", lambda x: x.mean() * 100),
                Avg_Monthly_USD=("MonthlyCharges", "mean"),
                Avg_Tenure_Bln=("tenure", "mean"),
                Revenue_Lost_USD=("MonthlyCharges", lambda x: x[df_filtered.loc[x.index, "Churn_bin"] == 1].sum())
            )
            .round(2)
            .reset_index()
        )
        st.dataframe(tbl, use_container_width=True, hide_index=True)

# HALAMAN: PCA
elif page == "PCA":
    with st.container(border=True):
        sel_pca_labels = render_feature_selector("pca", default_preset="Top Pendorong Churn (6)")
        show_vec = st.checkbox("Tampilkan Panah Vektor Loading pada Biplot", value=True)

    pca_cols = [FEATURE_MAP[lbl] for lbl in sel_pca_labels]
    valid_pca_cols = [c for c in pca_cols if df_filtered[c].std() > 0]

    if len(df_filtered) < 10 or len(valid_pca_cols) < 3:
        st.warning("Aktifkan minimal 3 fitur yang memiliki variasi nilai pada segmen terfilter saat ini.")
    else:
        X_scaled = StandardScaler().fit_transform(df_filtered[valid_pca_cols])
        pca = PCA(n_components=len(valid_pca_cols))
        scores = pca.fit_transform(X_scaled)
        var_exp = pca.explained_variance_ratio_ * 100

        c_pca1, c_pca2 = st.columns([1.3, 1])
        with c_pca1:
            with st.container(border=True):
                st.subheader("PCA Biplot (PC1 vs PC2)")
                score_df = pd.DataFrame({
                    "PC1": scores[:, 0],
                    "PC2": scores[:, 1],
                    "Status": df_filtered["Churn"].map({"No": "Retained", "Yes": "Churned"}).values
                })
                fig_bi = px.scatter(
                    score_df,
                    x="PC1",
                    y="PC2",
                    color="Status",
                    opacity=0.45,
                    color_discrete_map={"Retained": COLOR_RETAINED, "Churned": COLOR_CHURNED},
                    labels={"PC1": f"PC1 ({var_exp[0]:.1f}%)", "PC2": f"PC2 ({var_exp[1]:.1f}%)"}
                )
                if show_vec:
                    loadings = pca.components_.T[:, :2]
                    dx = max(loadings[:, 0].max() - loadings[:, 0].min(), 1e-6)
                    dy = max(loadings[:, 1].max() - loadings[:, 1].min(), 1e-6)
                    sf = min((score_df["PC1"].max() - score_df["PC1"].min()) / dx,
                             (score_df["PC2"].max() - score_df["PC2"].min()) / dy) * 0.65
                    for i, vname in enumerate(valid_pca_cols):
                        xe, ye = loadings[i, 0] * sf, loadings[i, 1] * sf
                        fig_bi.add_annotation(
                            x=xe, y=ye, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                            showarrow=True, arrowhead=2, arrowwidth=1.8, arrowcolor="#E6EDF3"
                        )
                        fig_bi.add_annotation(
                            x=xe * 1.13, y=ye * 1.13, text=f"<b>{vname}</b>",
                            showarrow=False, font=dict(color="#F0F6FC", size=11)
                        )
                fig_bi.update_layout(legend_title="")
                apply_clean_layout(fig_bi, height=390)
                st.plotly_chart(fig_bi, use_container_width=True)

        with c_pca2:
            with st.container(border=True):
                st.subheader("Scree Plot (Varians)")
                pc_labels = [f"PC{i+1}" for i in range(len(var_exp))]
                fig_sc = go.Figure()
                fig_sc.add_bar(x=pc_labels, y=var_exp, name="Individual (%)", marker_color=COLOR_RETAINED)
                fig_sc.add_scatter(
                    x=pc_labels, y=np.cumsum(var_exp), mode="lines+markers",
                    name="Kumulatif (%)", line=dict(color=COLOR_CHURNED, width=2.2)
                )
                fig_sc.update_layout(yaxis_range=[0, 108], yaxis_title="Varians (%)", legend=dict(orientation="h", y=1.12))
                apply_clean_layout(fig_sc, height=390)
                st.plotly_chart(fig_sc, use_container_width=True)

        with st.container(border=True):
            st.subheader("Matriks Loading Komponen Utama")
            load_df = pd.DataFrame(pca.components_.T, index=valid_pca_cols, columns=pc_labels).round(4)
            st.dataframe(load_df, use_container_width=True)

# HALAMAN: K-MEANS
elif page == "K-Means":
    with st.container(border=True):
        k_val = st.slider("Jumlah Klaster (K):", min_value=2, max_value=5, value=3)
        sel_clust_labels = render_feature_selector("clust", default_preset="Numerik Utama (3)")

    clust_cols = [FEATURE_MAP[lbl] for lbl in sel_clust_labels]
    valid_clust_cols = [c for c in clust_cols if df_filtered[c].std() > 0]

    if len(df_filtered) < 10 or len(valid_clust_cols) < 2:
        st.warning("Aktifkan minimal 2 fitur yang memiliki variasi nilai pada segmen terfilter saat ini.")
    else:
        X_clust = StandardScaler().fit_transform(df_filtered[valid_clust_cols])
        km = KMeans(n_clusters=k_val, random_state=42, n_init=10)
        clusters = km.fit_predict(X_clust)
        sil = silhouette_score(X_clust, clusters)

        pca_2d = PCA(n_components=2).fit_transform(X_clust)
        c_df = pd.DataFrame({
            "PC1": pca_2d[:, 0],
            "PC2": pca_2d[:, 1],
            "Cluster": [f"Cluster {c+1}" for c in clusters]
        })

        cl1, cl2 = st.columns([1.3, 1])
        with cl1:
            with st.container(border=True):
                st.subheader(f"Peta Segmen Pelanggan (Silhouette = {sil:.3f})")
                fig_cl = px.scatter(
                    c_df,
                    x="PC1",
                    y="PC2",
                    color="Cluster",
                    opacity=0.55,
                    color_discrete_sequence=PALETTE_CLUSTER
                )
                fig_cl.update_layout(legend_title="")
                apply_clean_layout(fig_cl, height=380)
                st.plotly_chart(fig_cl, use_container_width=True)

        with cl2:
            with st.container(border=True):
                st.subheader("Elbow Method (Optimal K)")
                max_k = min(7, len(df_filtered))
                kr = list(range(1, max_k))
                inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_clust).inertia_ for k in kr]
                fig_el = px.line(
                    x=kr, y=inertias, markers=True,
                    labels={"x": "Jumlah Klaster (K)", "y": "Inertia (WCSS)"}
                )
                fig_el.update_traces(line_color=COLOR_RETAINED, marker=dict(color=COLOR_CHURNED, size=8))
                apply_clean_layout(fig_el, height=380)
                st.plotly_chart(fig_el, use_container_width=True)

        with st.container(border=True):
            st.subheader("Profil Risiko & Nilai Finansial Tiap Segmen")
            df_seg = df_filtered.copy()
            df_seg["Cluster"] = [f"Cluster {c+1}" for c in clusters]
            seg_tbl = (
                df_seg.groupby("Cluster")
                .agg(
                    Pelanggan=("customerID", "count"),
                    Proporsi_Pct=("customerID", lambda x: len(x) / len(df_filtered) * 100),
                    Avg_Tenure_Bln=("tenure", "mean"),
                    Avg_Monthly_USD=("MonthlyCharges", "mean"),
                    Avg_Total_USD=("TotalCharges", "mean"),
                    Churn_Rate_Pct=("Churn_bin", lambda x: x.mean() * 100),
                    Revenue_at_Risk_USD=("MonthlyCharges", lambda x: x[df_seg.loc[x.index, "Churn_bin"] == 1].sum())
                )
                .round(2)
                .reset_index()
            )
            st.dataframe(seg_tbl, use_container_width=True, hide_index=True)

# HALAMAN: SIMULASI CHURN
elif page == "Simulasi Churn":
    model, model_cols, model_auc = train_simulator_model(df)

    sim_left, sim_right = st.columns([1.2, 1])

    with sim_left:
        with st.container(border=True):
            st.subheader("Atur Profil Pelanggan")
            st.caption(f"Model Logistic Regression terkalibrasi pada {len(df):,} pelanggan (ROC-AUC = {model_auc:.3f})")

            s1, s2 = st.columns(2)
            in_tenure = s1.slider("Lama Berlangganan (Tenure / Bulan)", 1, 72, 6)
            in_monthly = s2.slider("Tagihan Bulanan ($)", 18.0, 120.0, 85.0, step=0.5)

            s3, s4 = st.columns(2)
            in_contract = s3.selectbox("Jenis Kontrak", ["Month-to-month", "One year", "Two year"])
            in_internet = s4.selectbox("Layanan Internet", ["Fiber optic", "DSL", "No"])

            s5, s6 = st.columns(2)
            in_sec = s5.selectbox("Online Security", ["No", "Yes", "No internet service"])
            in_tech = s6.selectbox("Tech Support", ["No", "Yes", "No internet service"])

            in_pay = st.selectbox(
                "Metode Pembayaran",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
            )

    input_df = pd.DataFrame([{
        "tenure": in_tenure,
        "MonthlyCharges": in_monthly,
        "Contract": in_contract,
        "InternetService": in_internet,
        "OnlineSecurity": in_sec,
        "TechSupport": in_tech,
        "PaymentMethod": in_pay
    }])
    input_encoded = pd.get_dummies(input_df, drop_first=False).reindex(columns=model_cols, fill_value=0)
    churn_prob = float(model.predict_proba(input_encoded)[0, 1]) * 100

    with sim_right:
        with st.container(border=True):
            st.subheader("Estimasi Probabilitas Churn")
            gauge_color = COLOR_CHURNED if churn_prob >= 50 else ("#D4A359" if churn_prob >= 30 else COLOR_RETAINED)
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=churn_prob,
                number={"suffix": "%", "font": {"size": 42, "color": "#F0F6FC"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#9BA3B0"},
                    "bar": {"color": gauge_color},
                    "bgcolor": "rgba(255,255,255,0.05)",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(76, 120, 168, 0.2)"},
                        {"range": [30, 50], "color": "rgba(212, 163, 89, 0.2)"},
                        {"range": [50, 100], "color": "rgba(209, 91, 86, 0.25)"}
                    ]
                }
            ))
            apply_clean_layout(fig_gauge, height=260)
            st.plotly_chart(fig_gauge, use_container_width=True)

            if churn_prob >= 50:
                st.error(f"**Risiko Tinggi ({churn_prob:.1f}%):** Disarankan menawarkan migrasi ke kontrak tahunan dengan diskon atau bundling *OnlineSecurity*.")
            elif churn_prob >= 30:
                st.warning(f"**Risiko Menengah ({churn_prob:.1f}%):** Perlu pemantauan berkala dan insentif peralihan ke pembayaran otomatis (*auto-pay*).")
            else:
                st.success(f"**Risiko Rendah ({churn_prob:.1f}%):** Profil pelanggan tergolong stabil dan loyal.")
