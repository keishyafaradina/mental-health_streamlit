"""
fitur.py : Feature engineering untuk proyek Prediksi Risiko Kesehatan Mental Mahasiswa.

File ini DIPAKAI OLEH notebook dan app.py. Letakkan di folder yang sama dengan keduanya.
Transformer ini menjadi bagian dari Pipeline, sehingga fitur turunan dihitung otomatis
(di training maupun di aplikasi) hanya dari kolom mentah. Form aplikasi tidak perlu berubah.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FITUR_BARU = [
    "Rasio_Medsos_Tidur",
    "Jam_Sehat",
    "Unlock_per_Jam_Medsos",
    "Kurang_Tidur",
]

FITUR_DEF = {
    "Rasio_Medsos_Tidur": "Avg_Daily_Usage_Hours / Sleep_Hours_Per_Night (jam medsos untuk setiap 1 jam tidur)",
    "Jam_Sehat": "Study_Hours + Physical_Activity_Hours (total jam belajar dan aktivitas fisik)",
    "Unlock_per_Jam_Medsos": "Daily_Unlocks / Avg_Daily_Usage_Hours (seberapa sering membuka HP per jam pemakaian)",
    "Kurang_Tidur": "1 jika Sleep_Hours_Per_Night < 6 jam, selain itu 0",
}


class TambahFitur(BaseEstimator, TransformerMixin):
    """Menambahkan fitur turunan ke DataFrame. Tidak mengubah kolom asli."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        usage = X["Avg_Daily_Usage_Hours"].astype(float)
        sleep = X["Sleep_Hours_Per_Night"].astype(float)
        study = X["Study_Hours"].astype(float)
        phys = X["Physical_Activity_Hours"].astype(float)
        unlocks = X["Daily_Unlocks"].astype(float)

        X["Rasio_Medsos_Tidur"] = usage / sleep.where(sleep > 0)
        X["Jam_Sehat"] = study + phys
        X["Unlock_per_Jam_Medsos"] = unlocks / usage.where(usage > 0)
        X["Kurang_Tidur"] = (sleep < 6).astype(float).where(sleep.notna())
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.feature_names_in_) + FITUR_BARU, dtype=object)
