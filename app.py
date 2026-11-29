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
    page_title="Telco Analytics — Customer Churn Workspace",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Palet Warna Warm Editorial (Charcoal Ink & Muted Terracotta)
COLOR_INK = "#262523"
COLOR_CLAY = "#C25949"
COLOR_STONE = "#78756E"
PALETTE_CLUSTER = ["#262523", "#C25949", "#6B7B8C", "#C58F5D", "#8E8B82"]

# CSS Kustom: Warm Off-White Canvas, Sidebar Pill Nav, & Editorial Cards
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #181817;
    }

    /* Latar Utama Warm Off-White */
    [data-testid="stAppViewContainer"], .main {
        background-color: #F8F7F4 !important;
        color: #181817 !important;
    }
    [data-testid="stHeader"] {
        background-color: rgba(248, 247, 244, 0.88) !important;
    }

    /* Sidebar Warm Sand */
    [data-testid="stSidebar"] {
        background-color: #F2F0EC !important;
        border-right: 1px solid #E5E2DC !important;
    }
    [data-testid="stSidebar"] * {
        color: #181817;
    }

    /* Navigasi Sidebar Bergaya Pill Minimalis */
    [data-testid="stSidebar"] div[role="radiogroup"] > label {
        background-color: transparent;
        border-radius: 10px;
        padding: 8px 14px;
        margin-bottom: 3px;
        transition: all 0.15s ease;
        cursor: pointer;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: #EAE7E0;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background-color: #E5E2DA !important;
        font-weight: 600 !important;
    }

    /* Warna Aksen Checkbox & Slider */
    input[type="checkbox"] {
        accent-color: #262523 !important;
    }

    /* Kartu Kontainer Putih Bersih (st.container(border=True)) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #EAE7E1 !important;
        border-radius: 16px !important;
        box-shadow: 0 2px 10px rgba(24, 24, 23, 0.025) !important;
        padding: 8px 12px !important;
    }

    /* Tombol Preset & Reset Minimalis */
    .stButton > button {
        background-color: #FFFFFF !important;
        color: #181817 !important;
        border: 1px solid #DFDCD4 !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        font-size: 0.84rem !important;
        padding: 0.42rem 0.85rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button:hover {
        background-color: #F2F0EC !important;
        border-color: #262523 !important;
    }

    /* Tipografi Kicker Uppercase Tracked */
    .kicker {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #8C8982;
        margin-bottom: 4px;
    }

    /* Top Bar Editorial */
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 16px;
        margin-bottom: 22px;
        border-bottom: 1px solid #E8E5DF;
    }
    .brand-title {
        font-size: 0.88rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        color: #181817;
    }
    .brand-sub {
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        color: #8C8982;
        margin-left: 14px;
    }

    /* Hero Editorial */
    .hero-wrap {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        margin-bottom: 26px;
        gap: 24px;
    }
    .hero-headline {
        font-size: 2.5rem;
        font-weight: 700;
        color: #181817;
        line-height: 1.12;
        letter-spacing: -0.03em;
        margin: 0 0 10px 0;
    }
    .hero-desc {
        font-size: 0.95rem;
        color: #78756E;
        margin: 0;
    }
    .hero-meta {
        text-align: right;
        min-width: 170px;
    }
    .hero-meta-val {
        font-size: 1.25rem;
        font-weight: 700;
        color: #181817;
        margin: 2px 0;
    }

    /* 4-Card KPI Row */
    .ed-kpi {
        background-color: #FFFFFF;
        border: 1px solid #EAE7E1;
        border-radius: 16px;
        padding: 20px 22px;
        box-shadow: 0 2px 10px rgba(24, 24, 23, 0.025);
        height: 100%;
    }
    .ed-kpi-title {
        font-size: 0.84rem;
        font-weight: 500;
        color: #78756E;
        margin-bottom: 10px;
    }
    .ed-kpi-num {
        font-size: 2.1rem;
        font-weight: 700;
        color: #181817;
        line-height: 1.1;
        letter-spacing: -0.025em;
        margin-bottom: 10px;
    }
    .ed-kpi-foot {
        font-size: 0.8rem;
        color: #8C8982;
    }
    .ed-kpi-foot-alert {
        font-size: 0.8rem;
        color: #C25949;
        font-weight: 600;
    }

    /* Header di Dalam Kartu Modul */
    .mod-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }
    .mod-title {
        font-size: 1.22rem;
        font-weight: 700;
        color: #181817;
        letter-spacing: -0.015em;
        margin: 0 0 2px 0;
    }
    .mod-desc {
        font-size: 0.86rem;
        color: #78756E;
        margin: 0 0 12px 0;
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

    # Encoding indikator biner untuk PCA & Clustering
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

# Sidebar: Navigasi & Multi-Checkbox Filter
with st.sidebar:
    st.markdown("<div class='kicker' style='margin-top:4px;'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigasi",
        ["Overview", "EDA", "PCA", "K-Means", "Simulasi Churn"],
        label_visibility="collapsed"
    )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='kicker'>SEGMENT FILTERS</div>", unsafe_allow_html=True)

    if "filter_ver" not in st.session_state:
        st.session_state.filter_ver = 0
    fv = st.session_state.filter_ver

    uploaded_file = st.file_uploader(
        "Ganti dataset CSV (opsional)",
        type=["csv"],
        help="Unggah file CSV Telco Churn lain jika diperlukan."
    )
    data_source = uploaded_file if uploaded_file is not None else "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = load_and_clean(data_source)

    with st.expander("Jenis Kontrak", expanded=True):
        contract_opts = ["Month-to-month", "One year", "Two year"]
        sel_contract = [
            c for c in contract_opts
            if st.checkbox(c, value=True, key=f"f_contract_{c}_{fv}")
        ]

    with st.expander("Layanan Internet", expanded=True):
        internet_opts = ["Fiber optic", "DSL", "No"]
        sel_internet = [
            i for i in internet_opts
            if st.checkbox(i, value=True, key=f"f_internet_{i}_{fv}")
        ]

    with st.expander("Gender & Metode Bayar", expanded=False):
        st.caption("Gender")
        g_col1, g_col2 = st.columns(2)
        sel_gender = []
        if g_col1.checkbox("Female", value=True, key=f"f_gender_F_{fv}"):
            sel_gender.append("Female")
        if g_col2.checkbox("Male", value=True, key=f"f_gender_M_{fv}"):
            sel_gender.append("Male")

        st.caption("Metode Pembayaran")
        pay_opts = [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
        sel_payment = [
            p for p in pay_opts
            if st.checkbox(p, value=True, key=f"f_pay_{p}_{fv}")
        ]

    tenure_range = st.slider(
        "Rentang Tenure (Bulan)",
        min_value=int(df["tenure"].min()),
        max_value=int(df["tenure"].max()),
        value=(int(df["tenure"].min()), int(df["tenure"].max())),
        key=f"f_tenure_{fv}"
    )

    if st.button("Reset Filter", use_container_width=True):
        st.session_state.filter_ver += 1
        st.rerun()

# Terapkan Filter Global
df_filtered = df[
    (df["Contract"].isin(sel_contract)) &
    (df["InternetService"].isin(sel_internet)) &
    (df["gender"].isin(sel_gender)) &
    (df["PaymentMethod"].isin(sel_payment)) &
    (df["tenure"].between(tenure_range[0], tenure_range[1]))
].copy()

# Top Bar & Editorial Hero Section
st.markdown(f"""
<div class="topbar">
    <div>
        <span class="brand-title">S. TELCO ANALYTICS</span>
        <span class="brand-sub">CUSTOMER CHURN ENVIRONMENT</span>
    </div>
    <div class="kicker" style="margin:0;">TELECOM RETENTION STUDY</div>
</div>
<div class="hero-wrap">
    <div>
        <h1 class="hero-headline">Make room for<br>clearer retention.</h1>
        <p class="hero-desc">Eksplorasi perilaku pelanggan, reduksi dimensi PCA, segmentasi K-Means, dan simulasi risiko dalam satu workspace.</p>
    </div>
    <div class="hero-meta">
        <div class="kicker">ACTIVE SCOPE</div>
        <div class="hero-meta-val">{len(df_filtered):,} / {len(df):,}</div>
        <div class="kicker">CLEAN OBSERVATIONS</div>
    </div>
</div>
""", unsafe_allow_html=True)

if len(df_filtered) == 0:
    st.warning("Tidak ada data yang cocok dengan kombinasi centang filter saat ini. Klik **Reset Filter** di sidebar.")
    st.stop()

# Hitung 4 KPI Utama
base_churn = df["Churn_bin"].mean() * 100
base_monthly = df["MonthlyCharges"].mean()
base_tenure = df["tenure"].mean()

total_cust = len(df_filtered)
churned_cust = int(df_filtered["Churn_bin"].sum())
churn_rate = (churned_cust / total_cust) * 100
avg_monthly = df_filtered["MonthlyCharges"].mean()
avg_tenure = df_filtered["tenure"].mean()
med_tenure = df_filtered["tenure"].median()

total_rev = df_filtered["MonthlyCharges"].sum()
rev_lost = df_filtered.loc[df_filtered["Churn_bin"] == 1, "MonthlyCharges"].sum()
rev_risk_pct = (rev_lost / total_rev * 100) if total_rev > 0 else 0
is_full = (total_cust == len(df))

# 4 Kartu KPI Proporsional (Bebas Angka Terpotong)
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="ed-kpi">
        <div class="ed-kpi-title">Active customers</div>
        <div class="ed-kpi-num">{total_cust:,}</div>
        <div class="ed-kpi-foot">{total_cust / len(df) * 100:.1f}% of dataset ({churned_cust:,} churned)</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    diff_c = churn_rate - base_churn
    foot_cls = "ed-kpi-foot-alert" if (not is_full and diff_c > 0.2) else "ed-kpi-foot"
    foot_txt = f"{diff_c:+.2f}% vs baseline ({base_churn:.2f}%)" if not is_full else f"${rev_lost:,.0f}/mo revenue at risk ({rev_risk_pct:.1f}%)"
    st.markdown(f"""
    <div class="ed-kpi">
        <div class="ed-kpi-title">Churn rate</div>
        <div class="ed-kpi-num">{churn_rate:.2f}%</div>
        <div class="{foot_cls}">{foot_txt}</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    diff_m = avg_monthly - base_monthly
    foot_m = f"${diff_m:+.2f} vs overall (${base_monthly:.2f})" if not is_full else f"Total billing ${total_rev:,.0f}/mo"
    st.markdown(f"""
    <div class="ed-kpi">
        <div class="ed-kpi-title">Avg monthly bill</div>
        <div class="ed-kpi-num">${avg_monthly:.2f}</div>
        <div class="ed-kpi-foot">{foot_m}</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    diff_t = avg_tenure - base_tenure
    foot_t = f"{diff_t:+.1f} mo vs overall ({base_tenure:.1f} mo)" if not is_full else f"Median tenure {med_tenure:.0f} months"
    st.markdown(f"""
    <div class="ed-kpi">
        <div class="ed-kpi-title">Avg tenure</div>
        <div class="ed-kpi-num">{avg_tenure:.1f} mo</div>
        <div class="ed-kpi-foot">{foot_t}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)

# Helper Layout Grafik Plotly Warm Editorial
def apply_editorial_chart(fig, height=340):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=12, r=12, t=20, b=16),
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#181817", size=12),
        xaxis=dict(gridcolor="#F2F0EC", linecolor="#E5E2DC", zeroline=False),
        yaxis=dict(gridcolor="#F2F0EC", linecolor="#E5E2DC", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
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
    "all": list(FEATURE_MAP.keys()),
    "top6": [
        "Tenure (Bulan)", "Monthly Charges ($)", "Total Charges ($)",
        "Kontrak Month-to-Month", "Internet Fiber Optic", "Bayar Electronic Check"
    ],
    "num3": ["Tenure (Bulan)", "Monthly Charges ($)", "Total Charges ($)"],
}

def render_checkbox_feature_selector(prefix, default_mode="top6"):
    all_labels = list(FEATURE_MAP.keys())
    for lbl in all_labels:
        cb_key = f"{prefix}_cb_{lbl}"
        if cb_key not in st.session_state:
            st.session_state[cb_key] = (lbl in PRESET_FEATURES[default_mode])

    def set_preset(mode_key):
        chosen_list = PRESET_FEATURES[mode_key]
        for lbl in all_labels:
            st.session_state[f"{prefix}_cb_{lbl}"] = (lbl in chosen_list)

    b1, b2, b3, b_info = st.columns([1.1, 1.4, 1.2, 1.5])
    b1.button("Pilih Semua (8)", key=f"{prefix}_btn_all", on_click=set_preset, args=("all",), use_container_width=True)
    b2.button("Top Pendorong (6)", key=f"{prefix}_btn_top6", on_click=set_preset, args=("top6",), use_container_width=True)
    b3.button("Numerik Saja (3)", key=f"{prefix}_btn_num3", on_click=set_preset, args=("num3",), use_container_width=True)

    selected = []
    row1_cols = st.columns(4)
    for idx, lbl in enumerate(all_labels[:4]):
        if row1_cols[idx].checkbox(lbl, key=f"{prefix}_cb_{lbl}"):
            selected.append(lbl)

    row2_cols = st.columns(4)
    for idx, lbl in enumerate(all_labels[4:]):
        if row2_cols[idx].checkbox(lbl, key=f"{prefix}_cb_{lbl}"):
            selected.append(lbl)

    b_info.markdown(
        f"<div style='text-align:right; padding-top:6px; color:#78756E; font-size:0.84rem;'>"
        f"Aktif: <b>{len(selected)}</b> dari {len(all_labels)} fitur</div>",
        unsafe_allow_html=True
    )
    return selected

# HALAMAN: OVERVIEW
if page == "Overview":
    st.markdown("""
    <div class="kicker">YOUR ANALYSIS</div>
    <h2 style="font-size:1.35rem; font-weight:700; color:#181817; margin:0 0 14px 0; letter-spacing:-0.02em;">Pick up where the data leads.</h2>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.35])

    with c1:
        with st.container(border=True):
            st.markdown("""
            <div class="mod-header">
                <span class="kicker">MOD — 01</span>
                <span class="kicker">RETENTION SPLIT</span>
            </div>
            <div class="mod-title">Churn Distribution</div>
            <div class="mod-desc">Proporsi pelanggan bertahan dibanding pelanggan berhenti pada segmen aktif.</div>
            """, unsafe_allow_html=True)

            retained_cust = total_cust - churned_cust
            fig_donut = go.Figure(data=[go.Pie(
                labels=["Retained", "Churned"],
                values=[retained_cust, churned_cust],
                hole=0.62,
                marker=dict(colors=[COLOR_INK, COLOR_CLAY]),
                textinfo="label+percent",
                textfont=dict(size=12),
                hovertemplate="%{label}: %{value:,} pelanggan (%{percent})<extra></extra>"
            )])
            fig_donut.update_layout(showlegend=False)
            apply_editorial_chart(fig_donut, height=310)
            st.plotly_chart(fig_donut, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown("""
            <div class="mod-header">
                <span class="kicker">MOD — 02</span>
                <span class="kicker">CONTRACT COMMITMENT</span>
            </div>
            <div class="mod-title">Customers by Contract Type</div>
            <div class="mod-desc">Perbandingan jumlah pelanggan bertahan dan churn berdasarkan durasi kontrak.</div>
            """, unsafe_allow_html=True)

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
                color_discrete_map={"Retained": COLOR_INK, "Churned": COLOR_CLAY},
                category_orders={"Contract": ["Month-to-month", "One year", "Two year"]}
            )
            fig_bar.update_layout(xaxis_title="", legend_title="")
            apply_editorial_chart(fig_bar, height=310)
            st.plotly_chart(fig_bar, use_container_width=True)

    with st.container(border=True):
        st.markdown("""
        <div class="mod-header">
            <span class="kicker">KEY TAKEAWAYS</span>
            <span class="kicker">EXECUTIVE SUMMARY</span>
        </div>
        <div class="mod-title">Ringkasan Temuan Segmen Aktif</div>
        """, unsafe_allow_html=True)
        med_churn_t = df_filtered.loc[df_filtered["Churn_bin"] == 1, "tenure"].median() if churned_cust > 0 else 0
        med_ret_t = df_filtered.loc[df_filtered["Churn_bin"] == 0, "tenure"].median() if (total_cust - churned_cust) > 0 else 0
        s1, s2, s3 = st.columns(3)
        s1.markdown(f"**Dampak Pendapatan**<br><span style='color:#78756E; font-size:0.88rem;'>Sebanyak <b>{churned_cust:,} pelanggan</b> berhenti berlangganan dengan potensi kehilangan <b>${rev_lost:,.0f}/bulan</b> ({rev_risk_pct:.1f}% dari total tagihan segmen).</span>", unsafe_allow_html=True)
        s2.markdown(f"**Pola Masa Langganan**<br><span style='color:#78756E; font-size:0.88rem;'>Median tenure pelanggan churn hanya <b>{med_churn_t:.0f} bulan</b>, jauh lebih singkat daripada pelanggan bertahan (<b>{med_ret_t:.0f} bulan</b>).</span>", unsafe_allow_html=True)
        s3.markdown("**Prioritas Retensi**<br><span style='color:#78756E; font-size:0.88rem;'>Kontrak <i>Month-to-month</i>, pembayaran <i>Electronic check</i>, dan ketiadaan <i>OnlineSecurity</i> merupakan pemicu utama churn.</span>", unsafe_allow_html=True)

# HALAMAN: EDA
elif page == "EDA":
    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        with st.container(border=True):
            st.markdown("""
            <div class="mod-header">
                <span class="kicker">EDA — 01</span>
                <span class="kicker">CATEGORY BREAKDOWN</span>
            </div>
            <div class="mod-title">Perbandingan Kategori Pelanggan</div>
            """, unsafe_allow_html=True)

            ctrl1, ctrl2 = st.columns([1.2, 1])
            cat_var = ctrl1.selectbox(
                "Variabel Pembanding",
                [
                    "Contract", "PaymentMethod", "OnlineSecurity", "TechSupport",
                    "InternetService", "PaperlessBilling", "Dependents",
                    "SeniorCitizen", "Partner", "gender"
                ]
            )
            view_mode = ctrl2.radio("Skala Grafik", ["Proporsi (%)", "Jumlah"], horizontal=True)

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
                color_discrete_map={"Retained": COLOR_INK, "Churned": COLOR_CLAY},
                labels={"Value": y_lbl, cat_var: ""}
            )
            fig_comp.update_layout(legend_title="")
            apply_editorial_chart(fig_comp, height=340)
            st.plotly_chart(fig_comp, use_container_width=True)

    with right_col:
        with st.container(border=True):
            st.markdown("""
            <div class="mod-header">
                <span class="kicker">EDA — 02</span>
                <span class="kicker">STATISTICAL ASSOCIATION</span>
            </div>
            <div class="mod-title">Kekuatan Pengaruh (Cramér's V)</div>
            """, unsafe_allow_html=True)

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
                    color_discrete_sequence=[COLOR_INK]
                )
                fig_v.update_traces(textposition="outside")
                fig_v.update_layout(
                    xaxis_title="Asosiasi dengan Churn (0 – 1)",
                    yaxis_title="",
                    xaxis_range=[0, max(assoc_df["Cramers_V"]) * 1.18]
                )
                apply_editorial_chart(fig_v, height=405)
                st.plotly_chart(fig_v, use_container_width=True)
            else:
                st.info("Centang lebih dari 1 kategori pada filter sidebar untuk menghitung asosiasi variabel.")

    with st.container(border=True):
        st.markdown(f"""
        <div class="mod-header">
            <span class="kicker">EDA — 03</span>
            <span class="kicker">METRIC TABLE</span>
        </div>
        <div class="mod-title">Ringkasan Metrik per Kategori ({cat_var})</div>
        """, unsafe_allow_html=True)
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
        st.markdown("""
        <div class="mod-header">
            <span class="kicker">DIMENSIONALITY REDUCTION</span>
            <span class="kicker">FEATURE SELECTION</span>
        </div>
        <div class="mod-title">Konfigurasi Variabel Principal Component Analysis</div>
        """, unsafe_allow_html=True)
        sel_pca_labels = render_checkbox_feature_selector("pca", default_mode="top6")
        show_vec = st.checkbox("Tampilkan panah vektor loading pada Biplot", value=True)

    pca_cols = [FEATURE_MAP[lbl] for lbl in sel_pca_labels]
    valid_pca_cols = [c for c in pca_cols if df_filtered[c].std() > 0]

    if len(df_filtered) < 10 or len(valid_pca_cols) < 3:
        st.warning("Centang minimal 3 fitur yang memiliki variasi nilai pada segmen terfilter saat ini.")
    else:
        X_scaled = StandardScaler().fit_transform(df_filtered[valid_pca_cols])
        pca = PCA(n_components=len(valid_pca_cols))
        scores = pca.fit_transform(X_scaled)
        var_exp = pca.explained_variance_ratio_ * 100

        c_pca1, c_pca2 = st.columns([1.3, 1])
        with c_pca1:
            with st.container(border=True):
                st.markdown("""
                <div class="mod-header">
                    <span class="kicker">PCA — 01</span>
                    <span class="kicker">2D PROJECTION</span>
                </div>
                <div class="mod-title">PCA Biplot (PC1 vs PC2)</div>
                """, unsafe_allow_html=True)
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
                    color_discrete_map={"Retained": COLOR_INK, "Churned": COLOR_CLAY},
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
                            showarrow=True, arrowhead=2, arrowwidth=1.8, arrowcolor="#181817"
                        )
                        fig_bi.add_annotation(
                            x=xe * 1.13, y=ye * 1.13, text=f"<b>{vname}</b>",
                            showarrow=False, font=dict(color="#181817", size=11)
                        )
                fig_bi.update_layout(legend_title="")
                apply_editorial_chart(fig_bi, height=370)
                st.plotly_chart(fig_bi, use_container_width=True)

        with c_pca2:
            with st.container(border=True):
                st.markdown("""
                <div class="mod-header">
                    <span class="kicker">PCA — 02</span>
                    <span class="kicker">EXPLAINED VARIANCE</span>
                </div>
                <div class="mod-title">Scree Plot Komponen</div>
                """, unsafe_allow_html=True)
                pc_labels = [f"PC{i+1}" for i in range(len(var_exp))]
                fig_sc = go.Figure()
                fig_sc.add_bar(x=pc_labels, y=var_exp, name="Individual (%)", marker_color=COLOR_INK)
                fig_sc.add_scatter(
                    x=pc_labels, y=np.cumsum(var_exp), mode="lines+markers",
                    name="Kumulatif (%)", line=dict(color=COLOR_CLAY, width=2.2)
                )
                fig_sc.update_layout(yaxis_range=[0, 108], yaxis_title="Varians (%)")
                apply_editorial_chart(fig_sc, height=370)
                st.plotly_chart(fig_sc, use_container_width=True)

        with st.container(border=True):
            st.markdown("""
            <div class="mod-header">
                <span class="kicker">PCA — 03</span>
                <span class="kicker">EIGENVECTORS</span>
            </div>
            <div class="mod-title">Matriks Loading Komponen Utama</div>
            """, unsafe_allow_html=True)
            load_df = pd.DataFrame(pca.components_.T, index=valid_pca_cols, columns=pc_labels).round(4)
            st.dataframe(load_df, use_container_width=True)

# HALAMAN: K-MEANS
elif page == "K-Means":
    with st.container(border=True):
        st.markdown("""
        <div class="mod-header">
            <span class="kicker">UNSUPERVISED SEGMENTATION</span>
            <span class="kicker">CLUSTERING SETUP</span>
        </div>
        <div class="mod-title">Konfigurasi K-Means Clustering</div>
        """, unsafe_allow_html=True)
        k_val = st.slider("Jumlah Klaster (K):", min_value=2, max_value=5, value=3)
        sel_clust_labels = render_checkbox_feature_selector("clust", default_mode="num3")

    clust_cols = [FEATURE_MAP[lbl] for lbl in sel_clust_labels]
    valid_clust_cols = [c for c in clust_cols if df_filtered[c].std() > 0]

    if len(df_filtered) < 10 or len(valid_clust_cols) < 2:
        st.warning("Centang minimal 2 fitur yang memiliki variasi nilai pada segmen terfilter saat ini.")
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
                st.markdown(f"""
                <div class="mod-header">
                    <span class="kicker">CLUSTER — 01</span>
                    <span class="kicker">SILHOUETTE = {sil:.3f}</span>
                </div>
                <div class="mod-title">Peta Segmen Pelanggan (Proyeksi 2D)</div>
                """, unsafe_allow_html=True)
                fig_cl = px.scatter(
                    c_df,
                    x="PC1",
                    y="PC2",
                    color="Cluster",
                    opacity=0.55,
                    color_discrete_sequence=PALETTE_CLUSTER
                )
                fig_cl.update_layout(legend_title="")
                apply_editorial_chart(fig_cl, height=365)
                st.plotly_chart(fig_cl, use_container_width=True)

        with cl2:
            with st.container(border=True):
                st.markdown("""
                <div class="mod-header">
                    <span class="kicker">CLUSTER — 02</span>
                    <span class="kicker">INERTIA EVALUATION</span>
                </div>
                <div class="mod-title">Elbow Method (Optimal K)</div>
                """, unsafe_allow_html=True)
                max_k = min(7, len(df_filtered))
                kr = list(range(1, max_k))
                inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_clust).inertia_ for k in kr]
                fig_el = px.line(
                    x=kr, y=inertias, markers=True,
                    labels={"x": "Jumlah Klaster (K)", "y": "Inertia (WCSS)"}
                )
                fig_el.update_traces(line_color=COLOR_INK, marker=dict(color=COLOR_CLAY, size=8))
                apply_editorial_chart(fig_el, height=365)
                st.plotly_chart(fig_el, use_container_width=True)

        with st.container(border=True):
            st.markdown("""
            <div class="mod-header">
                <span class="kicker">CLUSTER — 03</span>
                <span class="kicker">SEGMENT PROFILE</span>
            </div>
            <div class="mod-title">Karakteristik & Risiko Churn Tiap Klaster</div>
            """, unsafe_allow_html=True)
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
            st.markdown(f"""
            <div class="mod-header">
                <span class="kicker">WHAT-IF SIMULATOR</span>
                <span class="kicker">ROC-AUC = {model_auc:.3f}</span>
            </div>
            <div class="mod-title">Atur Profil Pelanggan</div>
            <div class="mod-desc">Ubah parameter layanan di bawah untuk menguji sensitivitas risiko berhenti berlangganan.</div>
            """, unsafe_allow_html=True)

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
            st.markdown("""
            <div class="mod-header">
                <span class="kicker">PREDICTION OUTPUT</span>
                <span class="kicker">LOGISTIC MODEL</span>
            </div>
            <div class="mod-title">Estimasi Probabilitas Churn</div>
            """, unsafe_allow_html=True)
            gauge_color = COLOR_CLAY if churn_prob >= 50 else ("#C58F5D" if churn_prob >= 30 else COLOR_INK)
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=churn_prob,
                number={"suffix": "%", "font": {"size": 42, "color": "#181817"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#78756E"},
                    "bar": {"color": gauge_color},
                    "bgcolor": "#F2F0EC",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(38, 37, 35, 0.08)"},
                        {"range": [30, 50], "color": "rgba(197, 143, 93, 0.16)"},
                        {"range": [50, 100], "color": "rgba(194, 89, 73, 0.18)"}
                    ]
                }
            ))
            apply_editorial_chart(fig_gauge, height=255)
            st.plotly_chart(fig_gauge, use_container_width=True)

            if churn_prob >= 50:
                st.error(f"**Risiko Tinggi ({churn_prob:.1f}%):** Disarankan menawarkan migrasi ke kontrak tahunan atau bundling *OnlineSecurity*.")
            elif churn_prob >= 30:
                st.warning(f"**Risiko Menengah ({churn_prob:.1f}%):** Perlu pemantauan berkala dan insentif peralihan ke pembayaran otomatis (*auto-pay*).")
            else:
                st.success(f"**Risiko Rendah ({churn_prob:.1f}%):** Profil pelanggan tergolong stabil dan loyal.")
