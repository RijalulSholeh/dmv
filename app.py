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

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Telco Analytics — Customer Churn",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Palet Warna Warm Editorial (Charcoal Ink & Muted Terracotta)
COLOR_INK = "#262523"
COLOR_CLAY = "#C25949"
PALETTE_CLUSTER = ["#262523", "#C25949", "#5C768D", "#C58F5D", "#8E8B82"]

# 2. CSS Styling (Hanya Styling Tema Light Editorial & Anti-Chrome-Dark-Mode)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root, [data-testid="stApp"] {
        color-scheme: light !important;
        --primary-color: #262523 !important;
        --background-color: #F8F7F4 !important;
        --secondary-background-color: #F2F0EC !important;
        --text-color: #181817 !important;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #181817 !important;
    }

    /* Latar Utama & Ruang Atas Aman dari Toolbar */
    [data-testid="stAppViewContainer"], .main {
        background-color: #F8F7F4 !important;
        color: #181817 !important;
    }
    [data-testid="stAppViewContainer"] > .main .block-container {
        padding-top: 3.5rem !important;
        padding-bottom: 2.5rem !important;
    }
    [data-testid="stHeader"] {
        background-color: rgba(248, 247, 244, 0.92) !important;
    }
    [data-testid="stSidebar"] {
        background-color: #F2F0EC !important;
        border-right: 1px solid #E5E2DC !important;
    }

    /* Kunci Warna & Opasitas Teks Seluruh Komponen Streamlit */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] small,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] span,
    [data-testid="stCheckbox"] label p,
    [data-testid="stCheckbox"] label span,
    [data-testid="stRadio"] label p,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stSlider"] label,
    [data-testid="stSlider"] div[data-testid="stTickBarMin"],
    [data-testid="stSlider"] div[data-testid="stTickBarMax"],
    [data-testid="stThumbValue"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    h1, h2, h3 {
        color: #181817 !important;
        opacity: 1 !important;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] * {
        color: #6E6B64 !important;
        opacity: 1 !important;
    }

    /* Perbaiki Expander (Jenis Kontrak, dll.) agar Tidak Gelap */
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary {
        background-color: #FFFFFF !important;
        color: #181817 !important;
        border-color: #E5E2DC !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] summary:hover {
        background-color: #F8F7F4 !important;
    }

    /* Perbaiki Tombol Upload & Tombol Secondary agar Tidak Gelap */
    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
        border: 1px dashed #D6D2C8 !important;
    }
    [data-testid="stFileUploader"] section * {
        color: #181817 !important;
    }
    [data-testid="stFileUploader"] button,
    .stButton > button,
    button[kind="secondary"] {
        background-color: #F2F0EC !important;
        color: #181817 !important;
        border: 1px solid #DFDCD4 !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        font-size: 0.84rem !important;
        white-space: nowrap !important;
    }
    [data-testid="stFileUploader"] button:hover,
    .stButton > button:hover,
    button[kind="secondary"]:hover {
        background-color: #E5E2DA !important;
        border-color: #262523 !important;
    }

    /* Ikon SVG & Selectbox (Termasuk Semua Nested Wrapper di Dalamnya) */
    [data-testid="stSidebar"] svg,
    [data-testid="stExpander"] svg,
    div[data-baseweb="select"] svg {
        fill: #181817 !important;
        color: #181817 !important;
    }
    div[data-baseweb="select"],
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div > div,
    div[data-baseweb="base-input"] {
        background-color: #FFFFFF !important;
        border-color: #DFDCD4 !important;
        color: #181817 !important;
    }
    div[data-baseweb="select"] div,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input {
        color: #181817 !important;
        -webkit-text-fill-color: #181817 !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    div[data-baseweb="menu"],
    ul[role="listbox"],
    li[role="option"] {
        background-color: #FFFFFF !important;
        color: #181817 !important;
    }
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: #F2F0EC !important;
        color: #181817 !important;
    }

    /* Navigasi Sidebar Bergaya Pill (Sembunyikan Lingkaran Radio Merah) */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
        background-color: transparent !important;
        border-radius: 10px !important;
        padding: 8px 14px !important;
        margin-bottom: 3px !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background-color: #EAE7E0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-of-type {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background-color: #E5E2DA !important;
        font-weight: 700 !important;
    }

    /* Ubah Warna Centang Checkbox dari Merah ke Charcoal Ink */
    [data-testid="stCheckbox"] label > div:first-of-type {
        border-color: #8C8982 !important;
        background-color: #FFFFFF !important;
    }
    [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type {
        background-color: #262523 !important;
        border-color: #262523 !important;
    }
    input[type="checkbox"], input[type="radio"] {
        accent-color: #262523 !important;
    }

    /* Kartu Kontainer & Kartu KPI st.metric */
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #EAE7E1 !important;
        border-radius: 16px !important;
        box-shadow: 0 2px 10px rgba(24, 24, 23, 0.03) !important;
    }
    [data-testid="stMetric"] {
        padding: 16px 20px !important;
    }
    [data-testid="stMetricLabel"] p {
        color: #6E6B64 !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #181817 !important;
        font-weight: 700 !important;
        font-size: 1.75rem !important;
    }

    /* Perbaiki Kapsul Delta st.metric agar Terang & Tidak Terpotong */
    [data-testid="stMetricDelta"] {
        background-color: #F2F0EC !important;
        color: #57544E !important;
        padding: 3px 10px !important;
        border-radius: 8px !important;
        width: fit-content !important;
        max-width: 100% !important;
    }
    [data-testid="stMetricDelta"] > div {
        color: #57544E !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    [data-testid="stMetricDelta"] svg {
        display: none !important;
    }

    /* Kotak Alert / Callout Bawaan Streamlit (Target Outer & Inner div[role="alert"]) */
    [data-testid="stAlert"],
    [data-testid="stAlert"] > div,
    [data-testid="stAlertContainer"],
    div[role="alert"] {
        background-color: #F8F7F4 !important;
        color: #181817 !important;
        border: 1px solid #E2DFD7 !important;
        border-radius: 12px !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] em,
    div[role="alert"] * {
        color: #181817 !important;
    }
    [data-testid="stAlert"] svg,
    div[role="alert"] svg {
        fill: #262523 !important;
        color: #262523 !important;
    }
</style>
""", unsafe_allow_html=True)

# 3. Load & Pembersihan Data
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

# 4. Sidebar: Navigasi & Filter Multi-Checkbox
with st.sidebar:
    st.caption("WORKSPACE")
    page = st.radio(
        "Navigasi",
        ["Overview", "EDA", "PCA", "K-Means", "Simulasi Churn"],
        label_visibility="collapsed"
    )

    st.divider()
    st.caption("SEGMENT FILTERS")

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
        st.markdown("**Gender**")
        g_col1, g_col2 = st.columns(2)
        sel_gender = []
        if g_col1.checkbox("Female", value=True, key=f"f_gender_F_{fv}"):
            sel_gender.append("Female")
        if g_col2.checkbox("Male", value=True, key=f"f_gender_M_{fv}"):
            sel_gender.append("Male")

        st.markdown("**Metode Pembayaran**")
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

# 5. Header Halaman (Pure Streamlit Components)
head_left, head_right = st.columns([3, 1.15])
with head_left:
    st.caption("S. TELCO ANALYTICS · CUSTOMER CHURN ENVIRONMENT")
    st.title("Make room for clearer retention.")
    st.caption("Eksplorasi perilaku pelanggan, reduksi dimensi PCA, segmentasi K-Means, dan simulasi risiko dalam satu workspace.")

with head_right:
    with st.container(border=True):
        st.caption("ACTIVE SCOPE")
        st.subheader(f"{len(df_filtered):,} / {len(df):,}")
        st.caption("Observasi bersih")

if len(df_filtered) == 0:
    st.warning("Tidak ada data yang cocok dengan kombinasi centang filter saat ini. Klik **Reset Filter** di sidebar.")
    st.stop()

# 6. Baris 4 Kartu KPI Utama (st.metric Native)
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

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    label="Active customers",
    value=f"{total_cust:,}",
    delta=f"{total_cust / len(df) * 100:.0f}% data · {churned_cust:,} churn",
    delta_color="off",
    border=True
)

diff_c = churn_rate - base_churn
k2.metric(
    label="Churn rate",
    value=f"{churn_rate:.2f}%",
    delta=f"{diff_c:+.2f}% vs baseline" if not is_full else f"{rev_risk_pct:.1f}% revenue at risk",
    delta_color="off",
    border=True
)

diff_m = avg_monthly - base_monthly
k3.metric(
    label="Avg monthly bill",
    value=f"${avg_monthly:.2f}",
    delta=f"${diff_m:+.2f} vs overall" if not is_full else f"${rev_lost/1000:.1f}k/bln hilang",
    delta_color="off",
    border=True
)

diff_t = avg_tenure - base_tenure
k4.metric(
    label="Avg tenure",
    value=f"{avg_tenure:.1f} mo",
    delta=f"{diff_t:+.1f} bln vs overall" if not is_full else f"Median {med_tenure:.0f} bulan",
    delta_color="off",
    border=True
)

st.write("")

# Helper Layout Grafik Plotly Warm Editorial
def apply_editorial_chart(fig, height=350):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=16, r=16, t=48, b=24),
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#181817", size=12),
        xaxis=dict(
            gridcolor="#F2F0EC",
            linecolor="#E5E2DC",
            zeroline=False,
            title_font=dict(color="#181817"),
            tickfont=dict(color="#181817")
        ),
        yaxis=dict(
            gridcolor="#F2F0EC",
            linecolor="#E5E2DC",
            zeroline=False,
            title_font=dict(color="#181817"),
            tickfont=dict(color="#181817")
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.85)",
            font=dict(color="#181817")
        )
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

    b1, b2, b3 = st.columns(3)
    b1.button("Semua (8)", key=f"{prefix}_btn_all", on_click=set_preset, args=("all",), use_container_width=True)
    b2.button("Top Churn (6)", key=f"{prefix}_btn_top6", on_click=set_preset, args=("top6",), use_container_width=True)
    b3.button("Numerik (3)", key=f"{prefix}_btn_num3", on_click=set_preset, args=("num3",), use_container_width=True)

    selected = []
    col_left, col_right = st.columns(2)
    for idx, lbl in enumerate(all_labels):
        target_col = col_left if idx % 2 == 0 else col_right
        if target_col.checkbox(lbl, key=f"{prefix}_cb_{lbl}"):
            selected.append(lbl)

    st.caption(f"Fitur aktif terpilih: **{len(selected)}** dari {len(all_labels)} variabel")
    return selected

# HALAMAN: OVERVIEW
if page == "Overview":
    st.caption("YOUR ANALYSIS")
    st.subheader("Pick up where the data leads.")

    c1, c2 = st.columns([1, 1.35])

    with c1:
        with st.container(border=True):
            st.caption("MOD — 01 · RETENTION SPLIT")
            st.subheader("Churn Distribution")
            st.caption("Proporsi pelanggan bertahan dibanding pelanggan berhenti pada segmen aktif.")

            retained_cust = total_cust - churned_cust
            fig_donut = go.Figure(data=[go.Pie(
                labels=["Retained", "Churned"],
                values=[retained_cust, churned_cust],
                hole=0.62,
                marker=dict(colors=[COLOR_INK, COLOR_CLAY]),
                textinfo="label+percent",
                textfont=dict(size=12, color="#181817"),
                hovertemplate="%{label}: %{value:,} pelanggan (%{percent})<extra></extra>"
            )])
            fig_donut.update_layout(showlegend=False)
            apply_editorial_chart(fig_donut, height=315)
            st.plotly_chart(fig_donut, use_container_width=True, theme=None)

    with c2:
        with st.container(border=True):
            st.caption("MOD — 02 · CONTRACT COMMITMENT")
            st.subheader("Customers by Contract Type")
            st.caption("Perbandingan jumlah pelanggan bertahan dan churn berdasarkan durasi kontrak.")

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
            apply_editorial_chart(fig_bar, height=315)
            st.plotly_chart(fig_bar, use_container_width=True, theme=None)

    with st.container(border=True):
        st.caption("KEY TAKEAWAYS · EXECUTIVE SUMMARY")
        st.subheader("Ringkasan Temuan Segmen Aktif")
        med_churn_t = df_filtered.loc[df_filtered["Churn_bin"] == 1, "tenure"].median() if churned_cust > 0 else 0
        med_ret_t = df_filtered.loc[df_filtered["Churn_bin"] == 0, "tenure"].median() if (total_cust - churned_cust) > 0 else 0

        s1, s2, s3 = st.columns(3)
        s1.info(f"**Dampak Pendapatan:** Sebanyak **{churned_cust:,} pelanggan** berhenti dengan potensi kehilangan **${rev_lost:,.0f}/bulan** ({rev_risk_pct:.1f}% dari total tagihan segmen).")
        s2.info(f"**Pola Masa Langganan:** Median tenure pelanggan churn hanya **{med_churn_t:.0f} bulan**, jauh lebih singkat daripada pelanggan bertahan (**{med_ret_t:.0f} bulan**).")
        s3.info("**Prioritas Retensi:** Kontrak *Month-to-month*, pembayaran *Electronic check*, dan ketiadaan *OnlineSecurity* merupakan pemicu utama churn.")

# HALAMAN: EDA
elif page == "EDA":
    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        with st.container(border=True):
            st.caption("EDA — 01 · CATEGORY BREAKDOWN")
            st.subheader("Perbandingan Kategori Pelanggan")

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
            apply_editorial_chart(fig_comp, height=345)
            st.plotly_chart(fig_comp, use_container_width=True, theme=None)

    with right_col:
        with st.container(border=True):
            st.caption("EDA — 02 · STATISTICAL ASSOCIATION")
            st.subheader("Kekuatan Pengaruh (Cramér's V)")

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
                fig_v.update_traces(textposition="outside", textfont=dict(color="#181817"))
                fig_v.update_layout(
                    xaxis_title="Asosiasi dengan Churn (0 – 1)",
                    yaxis_title="",
                    xaxis_range=[0, max(assoc_df["Cramers_V"]) * 1.22]
                )
                apply_editorial_chart(fig_v, height=415)
                st.plotly_chart(fig_v, use_container_width=True, theme=None)
            else:
                st.info("Centang lebih dari 1 kategori pada filter sidebar untuk menghitung asosiasi variabel.")

    with st.container(border=True):
        st.caption("EDA — 03 · METRIC TABLE")
        st.subheader(f"Ringkasan Metrik per Kategori ({cat_var})")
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
        st.caption("DIMENSIONALITY REDUCTION · FEATURE SELECTION")
        st.subheader("Konfigurasi Variabel Principal Component Analysis")
        sel_pca_labels = render_checkbox_feature_selector("pca", default_mode="top6")
        show_vec = st.checkbox("Tampilkan panah vektor loading pada Biplot", value=True)

    pca_cols = [FEATURE_MAP[lbl] for lbl in sel_pca_labels]
    valid_pca_cols = [c for c in pca_cols if df_filtered[c].std() > 0]

    if len(df_filtered) < 10 or len(valid_pca_cols) < 3:
        st.warning("Centang minimal **3 fitur** yang memiliki variasi nilai pada segmen terfilter saat ini.")
    else:
        X_scaled = StandardScaler().fit_transform(df_filtered[valid_pca_cols])
        pca = PCA(n_components=len(valid_pca_cols))
        scores = pca.fit_transform(X_scaled)
        var_exp = pca.explained_variance_ratio_ * 100

        c_pca1, c_pca2 = st.columns([1.3, 1])
        with c_pca1:
            with st.container(border=True):
                st.caption("PCA — 01 · 2D PROJECTION")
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
                apply_editorial_chart(fig_bi, height=375)
                st.plotly_chart(fig_bi, use_container_width=True, theme=None)

        with c_pca2:
            with st.container(border=True):
                st.caption("PCA — 02 · EXPLAINED VARIANCE")
                st.subheader("Scree Plot Komponen")
                pc_labels = [f"PC{i+1}" for i in range(len(var_exp))]
                fig_sc = go.Figure()
                fig_sc.add_bar(x=pc_labels, y=var_exp, name="Individual (%)", marker_color=COLOR_INK)
                fig_sc.add_scatter(
                    x=pc_labels, y=np.cumsum(var_exp), mode="lines+markers",
                    name="Kumulatif (%)", line=dict(color=COLOR_CLAY, width=2.2)
                )
                fig_sc.update_layout(yaxis_range=[0, 108], yaxis_title="Varians (%)")
                apply_editorial_chart(fig_sc, height=375)
                st.plotly_chart(fig_sc, use_container_width=True, theme=None)

        with st.container(border=True):
            st.caption("PCA — 03 · EIGENVECTORS")
            st.subheader("Matriks Loading Komponen Utama")
            load_df = pd.DataFrame(pca.components_.T, index=valid_pca_cols, columns=pc_labels).round(4)
            st.dataframe(load_df, use_container_width=True)

# HALAMAN: K-MEANS
elif page == "K-Means":
    with st.container(border=True):
        st.caption("UNSUPERVISED SEGMENTATION · CLUSTERING SETUP")
        st.subheader("Konfigurasi K-Means Clustering")
        k_val = st.slider("Jumlah Klaster (K):", min_value=2, max_value=5, value=3)
        sel_clust_labels = render_checkbox_feature_selector("clust", default_mode="num3")

    clust_cols = [FEATURE_MAP[lbl] for lbl in sel_clust_labels]
    valid_clust_cols = [c for c in clust_cols if df_filtered[c].std() > 0]

    if len(df_filtered) < 10 or len(valid_clust_cols) < 2:
        st.warning("Centang minimal **2 fitur** yang memiliki variasi nilai pada segmen terfilter saat ini.")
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
                st.caption(f"CLUSTER — 01 · SILHOUETTE = {sil:.3f}")
                st.subheader("Peta Segmen Pelanggan (Proyeksi 2D)")
                fig_cl = px.scatter(
                    c_df,
                    x="PC1",
                    y="PC2",
                    color="Cluster",
                    opacity=0.55,
                    color_discrete_sequence=PALETTE_CLUSTER
                )
                fig_cl.update_layout(legend_title="")
                apply_editorial_chart(fig_cl, height=370)
                st.plotly_chart(fig_cl, use_container_width=True, theme=None)

        with cl2:
            with st.container(border=True):
                st.caption("CLUSTER — 02 · INERTIA EVALUATION")
                st.subheader("Elbow Method (Optimal K)")
                max_k = min(7, len(df_filtered))
                kr = list(range(1, max_k))
                inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_clust).inertia_ for k in kr]
                fig_el = px.line(
                    x=kr, y=inertias, markers=True,
                    labels={"x": "Jumlah Klaster (K)", "y": "Inertia (WCSS)"}
                )
                fig_el.update_traces(line_color=COLOR_INK, marker=dict(color=COLOR_CLAY, size=8))
                apply_editorial_chart(fig_el, height=370)
                st.plotly_chart(fig_el, use_container_width=True, theme=None)

        with st.container(border=True):
            st.caption("CLUSTER — 03 · SEGMENT PROFILE")
            st.subheader("Karakteristik & Risiko Churn Tiap Klaster")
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
            st.caption(f"WHAT-IF SIMULATOR · ROC-AUC = {model_auc:.3f}")
            st.subheader("Atur Profil Pelanggan")
            st.caption("Ubah parameter layanan di bawah untuk menguji sensitivitas risiko berhenti berlangganan.")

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
            st.caption("PREDICTION OUTPUT · LOGISTIC MODEL")
            st.subheader("Estimasi Probabilitas Churn")
            gauge_color = COLOR_CLAY if churn_prob >= 50 else ("#C58F5D" if churn_prob >= 30 else COLOR_INK)
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=churn_prob,
                number={"suffix": "%", "font": {"size": 40, "color": "#181817"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#78756E", "tickfont": {"color": "#181817", "size": 12}},
                    "bar": {"color": gauge_color},
                    "bgcolor": "#F2F0EC",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(38, 37, 35, 0.08)"},
                        {"range": [30, 50], "color": "rgba(197, 143, 93, 0.16)"},
                        {"range": [50, 100], "color": "rgba(194, 89, 73, 0.18)"}
                    ]
                }
            ))
            apply_editorial_chart(fig_gauge, height=275)
            fig_gauge.update_layout(margin=dict(l=32, r=32, t=24, b=16))
            st.plotly_chart(fig_gauge, use_container_width=True, theme=None)

            if churn_prob >= 50:
                st.error(f"**Risiko Tinggi ({churn_prob:.1f}%):** Disarankan menawarkan migrasi ke kontrak tahunan atau bundling *OnlineSecurity*.")
            elif churn_prob >= 30:
                st.warning(f"**Risiko Menengah ({churn_prob:.1f}%):** Perlu pemantauan berkala dan insentif peralihan ke pembayaran otomatis (*auto-pay*).")
            else:
                st.success(f"**Risiko Rendah ({churn_prob:.1f}%):** Profil pelanggan tergolong stabil dan loyal.")
