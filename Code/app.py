from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
ASSETS = BASE / "assets"

st.set_page_config(page_title="GBIF Indonesia | Clustering Dashboard", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1450px;}
[data-testid="stSidebar"] {background: #f2f6f2;}
h1,h2,h3 {color:#173d32;}
[data-testid="stMetric"] {background:#f4f8f4; border:1px solid #e1eae2; padding:12px 15px; border-radius:12px;}
.note {color:#61736a; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def csv(name):
    p = DATA / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

def img(name, caption=None):
    p = ASSETS / name
    if p.exists(): st.image(str(p), caption=caption, use_container_width=True)
    else: st.info(f"Gambar {name} tidak tersedia.")

def table(df, height=300):
    if df.empty: st.info("Data belum tersedia.")
    else: st.dataframe(df, use_container_width=True, hide_index=True, height=height)

def fmt(v):
    try: return f"{int(v):,}".replace(",", ".")
    except Exception: return str(v)

train = csv("train_grid_year.csv")
valid = csv("validation_grid_year.csv")
test = csv("test_grid_year.csv")
split = csv("split_summary.csv")
cleaning = csv("cleaning_log.csv")
eval_df = csv("evaluasi_test_tiga_model.csv")
ranks = csv("peringkat_metrik_test.csv")
timing = csv("waktu_training_inference.csv")
trainval = csv("metrik_train_validation_test.csv")
gap = csv("generalization_gap.csv")
profiles = {
    "K-Means": csv("profil_cluster_k-means.csv"),
    "GMM": csv("profil_cluster_gmm.csv"),
    "MLP Autoencoder + K-Means latent": csv("profil_cluster_mlp.csv"),
}
errors = {
    "Silhouette rendah": (csv("error_analysis_silhouette_rendah.csv"), "silhouette_sampel", "Sampel dengan Silhouette rendah cenderung berada dekat batas antar-cluster. Ini bukan prediksi benar atau salah."),
    "Ketidakpastian GMM": (csv("error_analysis_gmm_uncertainty.csv"), "probabilitas_maksimum", "Probabilitas maksimum yang lebih rendah menunjukkan GMM kurang yakin dalam menempatkan sampel ke satu cluster."),
    "Reconstruction error MLP": (csv("error_analysis_mlp_reconstruction.csv"), "reconstruction_error", "Reconstruction error yang tinggi menunjukkan Autoencoder lebih sulit merekonstruksi sampel tersebut."),
}
goals = csv("pencapaian_goals_bab3.csv")
lifecycle = csv("umpan_balik_lifecycle.csv")

model_images = {
    "K-Means": ("peta_test_k-means.png", "pca_test_k-means.png"),
    "GMM": ("peta_test_gmm.png", "pca_test_gmm.png"),
    "MLP Autoencoder + K-Means latent": ("peta_test_mlp.png", "pca_test_mlp.png"),
}

pages = ["Ringkasan", "Eksplorasi Data", "Hasil Clustering", "Evaluasi Model", "Analisis Cluster", "Peta & Wilayah", "Kesimpulan"]
st.sidebar.title("🌿 GBIF Indonesia")
st.sidebar.caption("Dashboard clustering biodiversitas")
page = st.sidebar.radio("Menu", pages)
st.sidebar.markdown("---")
st.sidebar.caption("Periode: 2015–2025")
st.sidebar.caption("Unit: grid 0,5° × 0,5° per tahun")
st.sidebar.caption("Sumber data: GBIF")

if page == "Ringkasan":
    st.title("Dashboard Clustering Biodiversitas Indonesia")
    st.markdown('<p class="note">Analisis catatan kemunculan biodiversitas Indonesia menggunakan data GBIF periode 2015–2025.</p>', unsafe_allow_html=True)
    total = len(train) + len(valid) + len(test)
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Sampel grid-tahun", fmt(total or 7465))
    k2.metric("Fitur model", "9")
    k3.metric("Model dibandingkan", fmt(len(eval_df) or 3))
    k4.metric("Periode", "2015–2025")
    l,r = st.columns([1,1])
    with l:
        st.subheader("Pembagian dataset")
        if not split.empty:
            # Kolom sesuai file sumber: Subset dan Jumlah sampel.
            fig = px.bar(split, x="Subset", y="Jumlah sampel", color="Subset", text="Jumlah sampel")
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah sampel")
            st.plotly_chart(fig, use_container_width=True)
            table(split, 180)
        else: st.info("Ringkasan split belum tersedia.")
    with r:
        st.subheader("Model dengan peringkat rata-rata terbaik")
        if not ranks.empty:
            best = ranks.sort_values("Rata-rata rank").iloc[0]
            st.metric("Model terbaik", str(best["Model"]))
            st.caption(f"Rata-rata rank: {best['Rata-rata rank']:.3f}")
        if not eval_df.empty:
            best_name = ranks.sort_values("Rata-rata rank").iloc[0]["Model"] if not ranks.empty else "K-Means"
            row = eval_df[eval_df["Model"] == best_name]
            if not row.empty:
                row = row.iloc[0]
                a,b,c = st.columns(3)
                a.metric("Silhouette", f"{row['Silhouette']:.3f}")
                b.metric("Davies-Bouldin", f"{row['Davies-Bouldin']:.3f}")
                c.metric("Calinski-Harabasz", f"{row['Calinski-Harabasz']:.1f}")
        st.write("K-Means memperoleh peringkat rata-rata terbaik dari tiga metrik. MLP Autoencoder + K-Means latent memperoleh nilai Calinski-Harabasz tertinggi.")
    st.subheader("Alur analisis")
    cols = st.columns(5)
    for col,(n,t,d) in zip(cols,[("01","Data GBIF","Catatan kemunculan"),("02","Preparation","Cleaning dan fitur"),("03","Modeling","K-Means, GMM, MLP latent"),("04","Evaluasi","Tiga metrik clustering"),("05","Interpretasi","Profil cluster dan peta")]):
        with col:
            st.markdown(f"### {n}\n**{t}**")
            st.caption(d)
    st.info("Jumlah catatan GBIF menggambarkan observasi yang terdokumentasi, bukan jumlah populasi organisme sebenarnya.")

elif page == "Eksplorasi Data":
    st.title("Eksplorasi Data")
    subset = st.selectbox("Pilih subset", ["Test", "Training", "Validation"])
    df = {"Test":test,"Training":train,"Validation":valid}[subset].copy()
    if df.empty: st.warning("File subset tidak ditemukan.")
    else:
        if "year" in df.columns:
            yrs = sorted(df.year.dropna().unique())
            if len(yrs) > 1:
                yr = st.slider("Rentang tahun", int(min(yrs)), int(max(yrs)), (int(min(yrs)), int(max(yrs))))
                df = df[df.year.between(*yr)]
        a,b,c = st.columns(3)
        a.metric("Jumlah grid-tahun", fmt(len(df)))
        b.metric("Total catatan", fmt(df.total_records.sum()))
        c.metric("Rata-rata kekayaan spesies", f"{df.species_richness.mean():.1f}")
        l,r = st.columns(2)
        with l:
            st.subheader("Tren jumlah catatan per tahun")
            yearly = df.groupby("year", as_index=False).total_records.sum()
            st.plotly_chart(px.line(yearly, x="year", y="total_records", markers=True, labels={"year":"Tahun","total_records":"Jumlah catatan"}), use_container_width=True)
        with r:
            st.subheader("Distribusi kekayaan spesies")
            st.plotly_chart(px.histogram(df, x="species_richness", nbins=30, labels={"species_richness":"Jumlah spesies"}), use_container_width=True)
        metric = st.selectbox("Variabel untuk boxplot", ["total_records","species_richness","family_richness","class_richness"])
        st.plotly_chart(px.box(df, y=metric, points="outliers"), use_container_width=True)
        st.subheader("Pratinjau data")
        table(df.head(50), 350)
    st.subheader("Log data cleaning")
    table(cleaning, 200)

elif page == "Hasil Clustering":
    st.title("Hasil Clustering")
    model = st.selectbox("Pilih model", list(profiles.keys()))
    df = profiles[model]
    if df.empty: st.warning("Profil cluster tidak tersedia.")
    else:
        a,b = st.columns(2)
        a.metric("Jumlah cluster", fmt(len(df)))
        b.metric("Jumlah anggota pada profil", fmt(df["jumlah_sampel"].sum()))
        l,r = st.columns([1,1.2])
        with l:
            st.subheader("Ukuran cluster")
            p = df.copy(); p["cluster"] = p.cluster.astype(str)
            fig = px.bar(p, x="cluster", y="jumlah_sampel", color="cluster", text="jumlah_sampel", labels={"cluster":"Cluster","jumlah_sampel":"Jumlah sampel"})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with r:
            st.subheader("Profil fitur per cluster")
            feats = [c for c in ["log_total_records","log_species_richness","log_family_richness","log_class_richness","prop_animalia","prop_plantae","prop_fungi","prop_other","prop_unknown"] if c in df.columns]
            if feats:
                heat = df.set_index("cluster")[feats]
                st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="RdYlGn", labels={"x":"Fitur","y":"Cluster","color":"Nilai rata-rata"}), use_container_width=True)
        st.caption("Nilai fitur pada profil merupakan rata-rata fitur yang telah distandardisasi.")
        table(df, 270)
    st.subheader("Visualisasi model")
    mapfile, pcafile = model_images[model]
    tab1,tab2 = st.tabs(["Peta clustering", "PCA clustering"])
    with tab1: img(mapfile, f"Peta hasil clustering — {model}")
    with tab2: img(pcafile, f"PCA hasil clustering — {model}")

elif page == "Evaluasi Model":
    st.title("Evaluasi Model")
    if eval_df.empty: st.warning("File evaluasi tidak ditemukan.")
    else:
        st.subheader("Metrik clustering pada data test")
        table(eval_df.round(4), 190)
        st.caption("Silhouette dan Calinski-Harabasz: semakin tinggi semakin baik. Davies-Bouldin: semakin rendah semakin baik.")
        l,r = st.columns(2)
        with l:
            st.plotly_chart(px.bar(eval_df, x="Model", y="Silhouette", color="Model", text_auto=".3f", title="Silhouette Score"), use_container_width=True)
        with r:
            st.plotly_chart(px.bar(eval_df, x="Model", y="Davies-Bouldin", color="Model", text_auto=".3f", title="Davies-Bouldin Index"), use_container_width=True)
        st.plotly_chart(px.bar(eval_df, x="Model", y="Calinski-Harabasz", color="Model", text_auto=".1f", title="Calinski-Harabasz Index"), use_container_width=True)
    st.subheader("Waktu training dan inference")
    if not timing.empty:
        l,r = st.columns(2)
        with l: st.plotly_chart(px.bar(timing, x="Model", y="Training time (detik)", color="Model", title="Waktu training"), use_container_width=True)
        with r: st.plotly_chart(px.bar(timing, x="Model", y="Inference time test (detik)", color="Model", title="Waktu inference"), use_container_width=True)
        table(timing.round(5), 180)
    st.subheader("Peringkat gabungan")
    table(ranks.round(4), 190)
    if not trainval.empty:
        st.subheader("Training vs validation")
        m = st.selectbox("Pilih metrik perbandingan", ["Silhouette","Davies-Bouldin","Calinski-Harabasz"])
        st.plotly_chart(px.bar(trainval, x="Model", y=m, color="Subset", barmode="group", title=f"{m}: Training dan Validation"), use_container_width=True)
    if not gap.empty:
        with st.expander("Lihat generalization gap"): table(gap.round(5), 180)

elif page == "Analisis Cluster":
    st.title("Analisis Cluster dan Error")
    chosen = st.selectbox("Jenis analisis", list(errors.keys()))
    df,col,desc = errors[chosen]
    st.info(desc)
    if df.empty: st.warning("File analisis tidak tersedia.")
    else:
        a,b = st.columns(2)
        a.metric("Sampel pada analisis", fmt(len(df)))
        if col in df.columns: b.metric(f"Rata-rata {col.replace('_',' ')}", f"{df[col].mean():.4f}")
        table(df.head(100), 440)
    st.caption("Analisis error pada clustering digunakan untuk meninjau sampel yang ambigu atau sulit direpresentasikan, bukan mengukur prediksi benar/salah.")

elif page == "Peta & Wilayah":
    st.title("Peta dan Sebaran Wilayah")
    st.markdown('<p class="note">Peta interaktif sebaran sampel data test berdasarkan koordinat pusat grid.</p>', unsafe_allow_html=True)
    if test.empty: st.warning("Data test tidak tersedia.")
    else:
        m = test.copy()
        years = sorted(m.year.dropna().unique().tolist())
        if years:
            selected = st.multiselect("Filter tahun", years, default=years)
            if selected: m = m[m.year.isin(selected)]
        color = st.selectbox("Warna titik berdasarkan", ["total_records","species_richness","family_richness"])
        fig = px.scatter_geo(m, lat="grid_lat_center", lon="grid_lon_center", color=color, size="total_records", hover_name="grid_id", hover_data={"year":True,"total_records":True,"species_richness":True,"grid_lat_center":False,"grid_lon_center":False}, scope="asia", projection="natural earth", labels={"total_records":"Jumlah catatan","species_richness":"Kekayaan spesies","family_richness":"Kekayaan famili"}, title="Sebaran grid pada data test")
        fig.update_geos(lonaxis_range=[94,142], lataxis_range=[-12,8], showcountries=True, showcoastlines=True)
        fig.update_layout(height=580, margin=dict(l=0,r=0,t=55,b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Peta interaktif ini menunjukkan lokasi sampel berdasarkan nilai fitur yang dipilih; bukan label cluster model.")
    st.markdown("---")
    model = st.selectbox("Peta hasil clustering", list(model_images.keys()), key="geo_model")
    img(model_images[model][0], f"Peta hasil clustering — {model}")

elif page == "Kesimpulan":
    st.title("Kesimpulan Proyek")
    st.markdown("""
    1. **K-Means menjadi model terbaik secara keseluruhan** berdasarkan rata-rata peringkat tiga metrik evaluasi.
    2. **MLP Autoencoder + K-Means latent** memperoleh nilai Calinski-Harabasz tertinggi, tetapi waktu training-nya lebih lama.
    3. **GMM** menghasilkan kualitas pemisahan cluster yang lebih rendah dibanding dua pendekatan lain pada data test.
    4. Profil cluster dan visualisasi geografis membantu melihat variasi pola catatan biodiversitas antar-grid dan tahun.
    """)
    if not eval_df.empty: table(eval_df.round(4), 190)
    st.warning("Jumlah catatan GBIF adalah jumlah observasi terdokumentasi, bukan ukuran populasi organisme di alam.")
    st.info("Implementasi deep learning pada proyek ini adalah MLP Autoencoder + K-Means pada ruang laten, bukan DEC end-to-end.")
    with st.expander("Pencapaian goals Bab 3"): table(goals, 250)
    with st.expander("Umpan balik lifecycle"): table(lifecycle, 230)

st.sidebar.markdown("---")
st.sidebar.caption("Dibangun dengan Streamlit + Plotly")
