from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

# ============================================================
# PROJECT UAS DATA SCIENCE — DASHBOARD MODEL TERBAIK: K-MEANS
# Dashboard ini hanya menampilkan hasil K-Means.
# Data yang ditampilkan berasal dari output final proyek; tidak ada
# pelatihan ulang model saat dashboard dijalankan.
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSET_DIR = BASE_DIR / "assets"

st.set_page_config(
    page_title="PROJECT UAS DATA SCIENCE",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.45rem; padding-bottom: 2.2rem; max-width: 1450px;}
[data-testid="stSidebar"] {background: #f3f7f3;}
h1, h2, h3 {color: #183b32;}
.hero-subtitle {color:#63766c; margin-top:-7px; font-size:1rem;}
div[data-testid="stMetric"] {background:#f4f8f4; border:1px solid #e1e9e2; padding:13px 16px; border-radius:12px;}
div[data-testid="stMetricLabel"] {color:#586d61;}
div[data-testid="stMetricValue"] {color:#183b32;}
hr {border-color:#e6ece7;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_csv(filename):
    path = DATA_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)

def show_table(df, height=300):
    if df is None or df.empty:
        st.info("Data untuk bagian ini belum tersedia.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, height=height)

def show_image(filename, caption=None):
    path = ASSET_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"File visualisasi {filename} belum tersedia.")

def fmt_int(value):
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return str(value)

# Data Preparation
train = load_csv("train_grid_year.csv")
validation = load_csv("validation_grid_year.csv")
test = load_csv("test_grid_year.csv")
split = load_csv("split_summary.csv")
cleaning = load_csv("cleaning_log.csv")

# Hasil K-Means saja — seluruh tabel evaluasi difilter ke model K-Means.
evaluation_all = load_csv("evaluasi_test_tiga_model.csv")
ranks_all = load_csv("peringkat_metrik_test.csv")
timing_all = load_csv("waktu_training_inference.csv")
train_val_all = load_csv("metrik_train_validation_test.csv")
gap_all = load_csv("generalization_gap.csv")
profile = load_csv("profil_cluster_k-means.csv")
error_sil = load_csv("error_analysis_silhouette_rendah.csv")

# Pastikan halaman hanya memuat baris K-Means.
evaluation = evaluation_all[evaluation_all.get("Model", pd.Series(dtype=str)) == "K-Means"].copy() if not evaluation_all.empty else pd.DataFrame()
ranks = ranks_all[ranks_all.get("Model", pd.Series(dtype=str)) == "K-Means"].copy() if not ranks_all.empty else pd.DataFrame()
timing = timing_all[timing_all.get("Model", pd.Series(dtype=str)) == "K-Means"].copy() if not timing_all.empty else pd.DataFrame()
train_val = train_val_all[train_val_all.get("Model", pd.Series(dtype=str)) == "K-Means"].copy() if not train_val_all.empty else pd.DataFrame()
gap = gap_all[gap_all.get("Model", pd.Series(dtype=str)) == "K-Means"].copy() if not gap_all.empty else pd.DataFrame()
if not error_sil.empty and "Model" in error_sil.columns:
    error_sil = error_sil[error_sil["Model"] == "K-Means"].copy()

sample_count = len(train) + len(validation) + len(test)

# Sidebar navigation
st.sidebar.title("🌿 PROJECT UAS DATA SCIENCE")
st.sidebar.caption("Analisis Clustering Biodiversitas Indonesia")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Menu Dashboard",
    ["Beranda", "Eksplorasi Data", "Hasil K-Means", "Evaluasi K-Means", "Peta Indonesia", "Kesimpulan"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Sumber: GBIF Indonesia, 2015–2025")
st.sidebar.caption("Unit analisis: grid geografis 0,5° × 0,5° per tahun")
st.sidebar.caption("Model yang ditampilkan: K-Means")

# ============================================================
# 1. BERANDA
# ============================================================
if page == "Beranda":
    st.title("PROJECT UAS DATA SCIENCE")
    st.markdown(
        '<p class="hero-subtitle">Analisis Clustering Biodiversitas Indonesia menggunakan model K-Means dan data GBIF periode 2015–2025.</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sampel grid-tahun", fmt_int(sample_count or 7465))
    c2.metric("Fitur model", "9")
    c3.metric("Jumlah cluster", fmt_int(len(profile) if not profile.empty else 5))
    c4.metric("Periode data", "2015–2025")

    st.divider()
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Pembagian Dataset")
        if not split.empty and {"Subset", "Jumlah sampel"}.issubset(split.columns):
            fig = px.bar(
                split, x="Subset", y="Jumlah sampel", color="Subset",
                text="Jumlah sampel", labels={"Subset":"Subset data", "Jumlah sampel":"Jumlah sampel"}
            )
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah sampel")
            st.plotly_chart(fig, use_container_width=True)
            show_table(split, 160)
        else:
            st.info("Ringkasan pembagian data belum tersedia.")

    with right:
        st.subheader("Model Utama: K-Means")
        st.success("K-Means dipilih sebagai model terbaik secara keseluruhan berdasarkan rata-rata peringkat tiga metrik evaluasi.")
        if not evaluation.empty:
            row = evaluation.iloc[0]
            a, b, c = st.columns(3)
            a.metric("Silhouette", f"{row['Silhouette']:.3f}")
            b.metric("Davies-Bouldin", f"{row['Davies-Bouldin']:.3f}")
            c.metric("Calinski-Harabasz", f"{row['Calinski-Harabasz']:.1f}")
        if not ranks.empty and "Rata-rata rank" in ranks.columns:
            st.metric("Rata-rata peringkat", f"{float(ranks.iloc[0]['Rata-rata rank']):.2f}")
        st.write("Dashboard ini difokuskan pada hasil K-Means agar pembahasan, profil cluster, evaluasi, dan peta lebih terarah.")

    st.divider()
    st.subheader("Alur Proyek")
    cols = st.columns(5)
    stages = [
        ("01", "Data GBIF", "Catatan kemunculan"),
        ("02", "Persiapan Data", "Cleaning dan fitur"),
        ("03", "K-Means", "Pembentukan cluster"),
        ("04", "Evaluasi", "Tiga metrik internal"),
        ("05", "Interpretasi", "Profil cluster dan peta"),
    ]
    for col, (number, title, desc) in zip(cols, stages):
        with col:
            st.markdown(f"### {number}")
            st.markdown(f"**{title}**")
            st.caption(desc)
    st.warning("Jumlah catatan GBIF merupakan jumlah observasi yang terdokumentasi, bukan jumlah populasi organisme sebenarnya.")

# ============================================================
# 2. EKSPLORASI DATA
# ============================================================
elif page == "Eksplorasi Data":
    st.title("Eksplorasi Data")
    st.caption("Meninjau data grid-tahun yang digunakan dalam proses clustering K-Means.")
    subset = st.selectbox("Pilih subset", ["Training", "Validation", "Test"])
    df = {"Training": train, "Validation": validation, "Test": test}[subset].copy()
    if df.empty:
        st.warning("File subset belum ditemukan.")
    else:
        if "year" in df.columns and not df["year"].dropna().empty:
            years = sorted(df["year"].dropna().astype(int).unique().tolist())
            selected = st.multiselect("Filter tahun", years, default=years)
            if selected:
                df = df[df["year"].isin(selected)]
        a, b, c = st.columns(3)
        a.metric("Jumlah sampel", fmt_int(len(df)))
        if "total_records" in df.columns:
            b.metric("Jumlah catatan", fmt_int(df["total_records"].sum()))
        if "species_richness" in df.columns:
            c.metric("Rata-rata kekayaan spesies", f"{df['species_richness'].mean():.2f}")
        left, right = st.columns(2)
        with left:
            st.subheader("Tren catatan per tahun")
            if {"year", "total_records"}.issubset(df.columns):
                by_year = df.groupby("year", as_index=False)["total_records"].sum()
                fig = px.line(by_year, x="year", y="total_records", markers=True,
                              labels={"year":"Tahun", "total_records":"Jumlah catatan"})
                st.plotly_chart(fig, use_container_width=True)
        with right:
            st.subheader("Distribusi kekayaan spesies")
            if "species_richness" in df.columns:
                fig = px.histogram(df, x="species_richness", nbins=30,
                                   labels={"species_richness":"Jumlah spesies"})
                st.plotly_chart(fig, use_container_width=True)
        if "total_records" in df.columns:
            st.subheader("Sebaran jumlah catatan")
            fig = px.box(df, y="total_records", points="outliers",
                         labels={"total_records":"Jumlah catatan"})
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("Pratinjau data")
        show_table(df.head(50), 380)

    st.divider()
    st.subheader("Log Data Cleaning")
    show_table(cleaning, 220)
    st.subheader("Visualisasi EDA")
    eda_images = [
        "Tren jumlah catatan kemunculan spesies.png",
        "Grafik_10 kelas taksonomi.png",
        "Grafik_15 nilai stateProvince.png",
    ]
    for name in eda_images:
        if (ASSET_DIR / name).exists():
            show_image(name, name)

# ============================================================
# 3. HASIL K-MEANS
# ============================================================
elif page == "Hasil K-Means":
    st.title("Hasil Clustering K-Means")
    st.caption("Profil fitur dan ukuran cluster berdasarkan hasil K-Means yang tersimpan.")
    if profile.empty:
        st.warning("Profil cluster K-Means belum ditemukan.")
    else:
        total_members = int(profile["jumlah_sampel"].sum()) if "jumlah_sampel" in profile.columns else 0
        a, b = st.columns(2)
        a.metric("Jumlah cluster", fmt_int(len(profile)))
        b.metric("Jumlah sampel pada profil", fmt_int(total_members))

        left, right = st.columns([1, 1.2])
        with left:
            st.subheader("Ukuran Setiap Cluster")
            if {"cluster", "jumlah_sampel"}.issubset(profile.columns):
                temp = profile.copy()
                temp["cluster"] = temp["cluster"].astype(str)
                fig = px.bar(temp, x="cluster", y="jumlah_sampel", color="cluster",
                             text="jumlah_sampel",
                             labels={"cluster":"Cluster", "jumlah_sampel":"Jumlah sampel"})
                fig.update_layout(showlegend=False, xaxis_title="Cluster")
                st.plotly_chart(fig, use_container_width=True)
        with right:
            st.subheader("Profil Fitur Cluster")
            feature_cols = [
                "log_total_records", "log_species_richness", "log_family_richness",
                "log_class_richness", "prop_animalia", "prop_plantae",
                "prop_fungi", "prop_other", "prop_unknown"
            ]
            cols = [col for col in feature_cols if col in profile.columns]
            if cols:
                heat = profile.set_index("cluster")[cols]
                fig = px.imshow(
                    heat, aspect="auto", color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0,
                    labels={"x":"Fitur", "y":"Cluster", "color":"Rata-rata fitur"}
                )
                fig.update_xaxes(tickangle=-35)
                st.plotly_chart(fig, use_container_width=True)
        st.caption("Nilai profil merupakan rata-rata fitur yang telah distandardisasi. Nilai positif menunjukkan nilai relatif di atas rata-rata data, sedangkan nilai negatif menunjukkan nilai relatif di bawah rata-rata.")
        show_table(profile, 260)

        tiny = profile[profile["jumlah_sampel"] <= 5] if "jumlah_sampel" in profile.columns else pd.DataFrame()
        if not tiny.empty:
            tiny_labels = ", ".join(tiny["cluster"].astype(str).tolist())
            st.warning(f"Cluster {tiny_labels} memiliki anggota sangat sedikit (maksimal 5 sampel). Kelompok ini perlu ditinjau lebih lanjut dan tidak otomatis dianggap sebagai kesalahan data.")

    st.divider()
    tab1, tab2 = st.tabs(["Peta Hasil K-Means", "PCA K-Means"])
    with tab1:
        show_image("peta_test_k-means.png", "Peta hasil clustering K-Means pada data test")
    with tab2:
        show_image("pca_test_k-means.png", "Visualisasi PCA hasil K-Means pada data test")

# ============================================================
# 4. EVALUASI K-MEANS
# ============================================================
elif page == "Evaluasi K-Means":
    st.title("Evaluasi Model K-Means")
    st.caption("Evaluasi internal clustering pada data test serta perbandingan training dan validation untuk K-Means.")
    if not evaluation.empty:
        row = evaluation.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Silhouette Score", f"{row['Silhouette']:.4f}")
        c2.metric("Davies-Bouldin Index", f"{row['Davies-Bouldin']:.4f}")
        c3.metric("Calinski-Harabasz Index", f"{row['Calinski-Harabasz']:.2f}")
        st.caption("Silhouette dan Calinski-Harabasz: semakin tinggi semakin baik. Davies-Bouldin: semakin rendah semakin baik.")
        show_table(evaluation.round(5), 110)
    else:
        st.warning("Hasil evaluasi test K-Means belum tersedia.")

    st.divider()
    st.subheader("Metrik Training dan Validation")
    if not train_val.empty:
        metric = st.selectbox("Pilih metrik", ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"])
        fig = px.bar(
            train_val, x="Subset", y=metric, color="Subset", text_auto=".4f",
            title=f"{metric} K-Means: Training dan Validation",
            labels={"Subset":"Subset data", metric:metric}
        )
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
        show_table(train_val.round(5), 160)

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Waktu Training")
        if not timing.empty:
            seconds = float(timing.iloc[0]["Training time (detik)"])
            st.metric("Training time", f"{seconds:.4f} detik")
    with right:
        st.subheader("Waktu Inference pada Test")
        if not timing.empty:
            seconds = float(timing.iloc[0]["Inference time test (detik)"])
            st.metric("Inference time", f"{seconds:.6f} detik")
    if not ranks.empty and "Rata-rata rank" in ranks.columns:
        st.metric("Rata-rata peringkat K-Means", f"{float(ranks.iloc[0]['Rata-rata rank']):.2f}")
    if not gap.empty:
        with st.expander("Lihat generalization gap K-Means"):
            show_table(gap.round(5), 130)

    st.divider()
    st.subheader("Sampel dengan Silhouette Rendah")
    st.info("Sampel dengan Silhouette rendah berada dekat batas antar-cluster atau kurang sesuai dengan cluster saat ini. Nilai ini bukan label benar atau salah.")
    if not error_sil.empty:
        st.metric("Jumlah sampel yang ditinjau", fmt_int(len(error_sil)))
        show_table(error_sil.head(50), 360)
    else:
        st.info("File analisis Silhouette rendah belum tersedia.")

# ============================================================
# 5. PETA INDONESIA
# ============================================================
elif page == "Peta Indonesia":
    st.title("Peta Sebaran Data GBIF Indonesia")
    st.caption("Peta interaktif menunjukkan lokasi pusat grid pada data test. Warna menunjukkan variabel observasi, bukan label cluster.")
    if test.empty:
        st.warning("Data test tidak ditemukan.")
    elif not {"grid_lat_center", "grid_lon_center"}.issubset(test.columns):
        st.warning("Kolom koordinat grid tidak tersedia.")
    else:
        df = test.copy()
        if "year" in df.columns:
            years = sorted(df["year"].dropna().astype(int).unique().tolist())
            selected_years = st.multiselect("Filter tahun", years, default=years)
            if selected_years:
                df = df[df["year"].isin(selected_years)]
        color_var = st.selectbox(
            "Warna titik berdasarkan",
            ["total_records", "species_richness", "family_richness", "class_richness"],
            format_func=lambda x: {
                "total_records":"Jumlah catatan", "species_richness":"Kekayaan spesies",
                "family_richness":"Kekayaan famili", "class_richness":"Kekayaan kelas"
            }[x]
        )
        fig = px.scatter_geo(
            df, lat="grid_lat_center", lon="grid_lon_center", color=color_var,
            size="total_records", hover_name="grid_id",
            hover_data={"year":True, "total_records":True, "species_richness":True,
                        "grid_lat_center":False, "grid_lon_center":False},
            projection="natural earth", scope="asia",
            labels={"total_records":"Jumlah catatan", "species_richness":"Kekayaan spesies",
                    "family_richness":"Kekayaan famili", "class_richness":"Kekayaan kelas"},
            title="Sebaran sampel grid pada data test"
        )
        fig.update_geos(lonaxis_range=[94, 142], lataxis_range=[-12, 8], showcountries=True, showcoastlines=True)
        fig.update_layout(height=570, margin=dict(l=0, r=0, t=55, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Setiap titik mewakili satu sampel grid-tahun. Jumlah catatan GBIF tidak sama dengan jumlah populasi organisme.")

    st.divider()
    st.subheader("Visualisasi Peta Hasil K-Means")
    show_image("peta_test_k-means.png", "Peta label cluster K-Means pada data test")

# ============================================================
# 6. KESIMPULAN
# ============================================================
elif page == "Kesimpulan":
    st.title("Kesimpulan Proyek")
    st.markdown("""
    1. **K-Means dipilih sebagai model utama** karena memperoleh rata-rata peringkat terbaik dari tiga metrik evaluasi pada pengujian proyek.
    2. Model membentuk **5 cluster** pada data test.
    3. Nilai Silhouette test sebesar **0,5401** menunjukkan pemisahan cluster yang cukup baik menurut metrik internal.
    4. Profil cluster, visualisasi PCA, dan peta membantu melihat variasi pola catatan biodiversitas antar-grid dan tahun.
    """)
    if not evaluation.empty:
        st.subheader("Ringkasan evaluasi K-Means")
        show_table(evaluation.round(5), 120)
    st.warning("Data GBIF menunjukkan catatan kemunculan yang terdokumentasi, bukan sensus jumlah populasi. Hasil dapat dipengaruhi aktivitas pengamatan, cakupan wilayah, dan kelengkapan pelaporan.")
    st.caption("Hasil clustering bersifat eksploratif dan tidak menggantikan survei lapangan.")

st.sidebar.markdown("---")
st.sidebar.caption("PROJECT UAS DATA SCIENCE · Model utama: K-Means")
