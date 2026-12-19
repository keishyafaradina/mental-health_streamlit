# Prediksi Risiko Kesehatan Mental Mahasiswa (Streamlit)

Mini Project End-to-End ML (CRISP-DM). Memprediksi risiko kesehatan mental mahasiswa dari
kebiasaan harian. Alat bantu skrining awal, bukan diagnosis medis.

## Isi folder
```
Mini_Project_Mental_Health_DecisionTree.ipynb   notebook CRISP-DM (jalankan Run All)
fitur.py               feature engineering (dipakai notebook DAN app.py)
app.py                 aplikasi Streamlit
model_terbaik.pkl      hasil notebook
model_metadata.json    hasil notebook
requirements.txt       versi library (untuk app dan Streamlit Cloud)
requirements-notebook.txt   library tambahan untuk menjalankan notebook di laptop
Student Social Media And Mental Health Impact.csv   dataset (taruh sendiri, tidak diunggah ke GitHub)
```

## Menjalankan di laptop
```
.venv\Scripts\activate
pip install -r requirements-notebook.txt
```
Buka notebook, pilih kernel `.venv`, klik **Run All** (model dan metadata akan diperbarui), lalu:
```
streamlit run app.py
```
Buka http://localhost:8501

## File yang diunggah ke GitHub (6 file, semuanya di root repositori)
`app.py`, `fitur.py`, `model_terbaik.pkl`, `model_metadata.json`, `requirements.txt`, `README.md`
(notebook boleh ditambahkan sebagai bukti proses)

## Deploy
share.streamlit.io > Create app > pilih repositori > Main file `app.py` > Advanced settings > Python 3.12 > Deploy.

## Catatan
- `fitur.py` wajib ikut diunggah, karena model memakai kelas `TambahFitur` dari file ini.
- Versi `scikit-learn` dan `imbalanced-learn` harus sama dengan saat model dilatih (sudah dikunci di `requirements.txt`).
