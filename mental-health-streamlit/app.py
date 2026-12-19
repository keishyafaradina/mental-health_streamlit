"""
Aplikasi Streamlit — Prediksi Risiko Kesehatan Mental Mahasiswa
Membaca `model_terbaik.pkl` (pipeline lengkap) dan `model_metadata.json`
yang dihasilkan oleh notebook (Bagian 9).

Jalankan:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_terbaik.pkl"
META_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(page_title="Risiko Kesehatan Mental Mahasiswa", page_icon="🧠", layout="centered")

# fitur.py WAJIB ada di folder yang sama: model memakai kelas TambahFitur (feature engineering) dari file ini.
try:
    import fitur  # noqa: F401
except ImportError:
    st.error("File `fitur.py` tidak ditemukan. Letakkan `fitur.py` di folder yang sama dengan `app.py` "
             "(dan unggah juga ke GitHub).")
    st.stop()

# Label ramah pengguna untuk setiap fitur (nama kolom dataset -> teks di form)
LABELS = {
    "Age": "Usia (tahun)",
    "Avg_Daily_Usage_Hours": "Rata-rata pemakaian media sosial per hari (jam)",
    "Daily_Unlocks": "Jumlah buka kunci HP per hari",
    "Study_Hours": "Jam belajar (jam)",
    "Physical_Activity_Hours": "Jam aktivitas fisik (jam)",
    "Sleep_Hours_Per_Night": "Jam tidur per malam (jam)",
    "Gender": "Jenis kelamin",
    "Country": "Negara",
    "Academic_Level": "Jenjang akademik",
    "Most_Used_Platform": "Platform paling sering dipakai",
    "Purpose_Of_Use": "Tujuan utama penggunaan",
}


@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def numeric_input(col, spec):
    """Buat widget angka sesuai tipe (int/float) dan rentang data latih."""
    label = LABELS.get(col, col)
    lo, hi, med = spec["min"], spec["max"], spec["median"]
    if spec["is_int"]:
        lo, hi = int(lo), int(hi)
        return st.slider(label, lo, hi, int(min(max(round(med), lo), hi)), step=1)
    return st.slider(label, float(lo), float(hi), float(min(max(med, lo), hi)), step=0.1)


def risk_band(p):
    if p < 0.33:
        return "Rendah", "success"
    if p < 0.66:
        return "Sedang", "warning"
    return "Tinggi", "error"


# ------------------------------------------------------------------ memuat model
if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "File `model_terbaik.pkl` dan/atau `model_metadata.json` tidak ditemukan. "
        "Jalankan notebook sampai Bagian 9, lalu letakkan kedua file di folder yang sama dengan `app.py`."
    )
    st.stop()

model, meta = load_artifacts()

st.title("🧠 Prediksi Risiko Kesehatan Mental Mahasiswa")
st.caption(
    f"Model: **{meta['model_name']}** · Definisi berisiko: Mental_Health_Score < {meta['risk_threshold']} "
    f"· Penanganan imbalance: {meta['imbalance_strategy']}"
)

if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
    st.warning(
        f"Versi scikit-learn berbeda (model dilatih dengan {meta['sklearn_version']}, "
        f"aplikasi memakai {sklearn.__version__}). Samakan versi di `requirements.txt` agar hasil akurat."
    )

tab_pred, tab_info = st.tabs(["Prediksi", "Tentang Model"])

# ------------------------------------------------------------------ tab prediksi
with tab_pred:
    with st.sidebar:
        st.header("Pengaturan")
        decision_thr = st.slider(
            "Ambang keputusan 'Berisiko'", 0.10, 0.90, 0.50, 0.05,
            help="Probabilitas minimal agar mahasiswa diklasifikasikan Berisiko. "
                 "Menurunkan ambang meningkatkan Recall (lebih sedikit kasus berisiko terlewat) "
                 "tetapi menambah false positive.",
        )
        st.info("Aplikasi ini adalah alat bantu skrining awal, **bukan diagnosis medis**.")

    st.subheader("Masukkan data kebiasaan harian")
    with st.form("form_prediksi"):
        col_a, col_b = st.columns(2)
        values = {}

        num_cols = list(meta["numeric_features"].keys())
        for i, col in enumerate(num_cols):
            with (col_a if i % 2 == 0 else col_b):
                values[col] = numeric_input(col, meta["numeric_features"][col])

        st.markdown("---")
        col_c, col_d = st.columns(2)
        cat_cols = list(meta["categorical_features"].keys())
        for i, col in enumerate(cat_cols):
            options = meta["categorical_features"][col]
            default = meta["default_categorical"].get(col, options[0])
            idx = options.index(default) if default in options else 0
            with (col_c if i % 2 == 0 else col_d):
                values[col] = st.selectbox(LABELS.get(col, col), options, index=idx)

        submitted = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

    if submitted:
        # Urutan kolom harus persis sama dengan saat training
        X_new = pd.DataFrame([values])[meta["input_columns"]]
        proba = float(model.predict_proba(X_new)[0, 1])
        is_risk = proba >= decision_thr
        band, kind = risk_band(proba)

        st.subheader("Hasil")
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas berisiko", f"{proba:.1%}")
        m2.metric("Klasifikasi", "Berisiko" if is_risk else "Aman")
        st.progress(min(max(proba, 0.0), 1.0))

        msg = f"Tingkat risiko: **{band}** (ambang keputusan {decision_thr:.0%})."
        getattr(st, kind)(msg)

        if is_risk:
            st.markdown(
                "**Saran awal:** pertimbangkan berkonsultasi dengan konselor kampus, "
                "kurangi durasi media sosial terutama sebelum tidur, dan tingkatkan jam tidur serta aktivitas fisik."
            )
        else:
            st.markdown("**Saran:** pertahankan pola tidur, belajar, dan aktivitas fisik yang seimbang.")

        with st.expander("Lihat data yang dimasukkan"):
            st.dataframe(X_new.T.rename(columns={0: "Nilai"}).astype(str))

# ------------------------------------------------------------------ tab info model
with tab_info:
    st.subheader("Ringkasan")
    st.markdown(
        f"""
- **Algoritma terpilih:** {meta['model_name']}
- **Target:** `Berisiko = 1` jika `Mental_Health_Score < {meta['risk_threshold']}`
- **Strategi imbalance:** {meta['imbalance_strategy']}
- **Fitur masukan (diisi pengguna):** {len(meta['input_columns'])} kolom (numerik dan kategorikal)
- **Fitur turunan (dihitung otomatis oleh model):** {len(meta.get('engineered_features', []))} fitur
- **Metrik utama:** F1-Score dan Recall kelas Berisiko
- `Stress_Level` dan `Mental_Health_Score` tidak dipakai sebagai fitur (mencegah data leakage)
"""
    )

    if meta.get("engineered_definitions"):
        with st.expander("Lihat fitur turunan (feature engineering)"):
            for nama, rumus in meta["engineered_definitions"].items():
                st.markdown(f"- `{nama}`: {rumus}")

    # Feature importance (jika model berbasis pohon)
    try:
        names = model.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(model.named_steps["model"].feature_importances_, index=names)
        st.subheader("Fitur paling berpengaruh")
        st.bar_chart(imp.sort_values(ascending=False).head(10)[::-1], horizontal=True)
    except Exception:
        st.caption("Feature importance tidak tersedia untuk model ini.")

    st.subheader("Rentang data latih")
    st.dataframe(
        pd.DataFrame(meta["numeric_features"]).T[["min", "median", "max"]].rename(index=LABELS)
    )
