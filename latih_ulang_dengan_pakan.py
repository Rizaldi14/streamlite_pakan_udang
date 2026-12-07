"""
Latih ulang 7 model XGBoost (t+1 .. t+7) dengan tambahan fitur 'Pakan' (pakan hari ini, kg).

Cara pakai (Google Colab):
  1. Unggah berkas ini + data harian Anda (CSV/Excel).
  2. Sesuaikan bagian KONFIGURASI di bawah (nama berkas & nama kolom).
  3. Jalankan:  !pip install xgboost pandas scikit-learn   lalu   %run latih_ulang_dengan_pakan.py
  4. Unduh folder `model_xgb_baru/`, ganti isi folder `model_xgb/` pada aplikasi Streamlit.
     Aplikasi otomatis menampilkan input "Pakan hari ini" karena membaca metadata.json.

Memakai sheet `Data_Bersih` dari dataset_5_kolam.xlsx, dengan kolom `Subset` (Latih/Uji) apa adanya.
Aturan target sama dengan model lama (sudah diverifikasi: model tanpa Pakan tereproduksi persis):
target t+h = Pakan pada DOC+h di kolam yang sama, dan baris fitur serta baris target harus
sama-sama berada di subset yang sama (Latih untuk melatih, Uji untuk menguji).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBRegressor

# ----------------------------------------------------------------- KONFIGURASI
BERKAS_DATA = "dataset_5_kolam.xlsx"  # berkas data (.csv / .xlsx)
SHEET = "Data_Bersih"                 # dipakai bila berkas Excel
KOLOM_SUBSET = "Subset"               # berisi "Latih" / "Uji"
KOLOM_POND = "Pond"
KOLOM_PAKAN = "Pakan"                # kolom pakan harian (kg) pada data Anda
FITUR_DASAR = ['DOC', 'MBW', 'Size', 'Biomassa', 'Luas',
               'pH_Pagi', 'pH_Siang', 'Suhu_Pagi', 'Suhu_Siang']
FITUR = FITUR_DASAR + ['Pakan']      # fitur baru: pakan hari ini
HORIZON = list(range(1, 8))
OUT = Path("model_xgb_baru")

PARAM = dict(n_estimators=500, learning_rate=0.05, max_depth=3, min_child_weight=1,
             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
             objective="reg:squarederror", random_state=42, n_jobs=-1)

# ----------------------------------------------------------------- DATA
df = pd.read_csv(BERKAS_DATA) if BERKAS_DATA.lower().endswith(".csv") else pd.read_excel(BERKAS_DATA, sheet_name=SHEET)
df = df.rename(columns={KOLOM_PAKAN: "Pakan"}).sort_values([KOLOM_POND, "DOC"]).reset_index(drop=True)


def siapkan(d: pd.DataFrame, h: int, fitur_set: list):
    """Kembalikan (data_latih, data_uji) untuk horizon h.
    Target = Pakan pada DOC+h (kolam sama); baris fitur & baris target harus di subset yang sama."""
    d = d.copy()
    g = d.groupby(KOLOM_POND)
    d["y"] = g["Pakan"].shift(-h)
    d["subset_target"] = g[KOLOM_SUBSET].shift(-h)
    d["selisih_doc"] = g["DOC"].shift(-h) - d["DOC"]
    ok = d["y"].notna() & (d["selisih_doc"] == h)
    latih = d[ok & (d[KOLOM_SUBSET] == "Latih") & (d["subset_target"] == "Latih")]
    uji = d[ok & (d[KOLOM_SUBSET] == "Uji") & (d["subset_target"] == "Uji")]
    return latih.dropna(subset=fitur_set), uji.dropna(subset=fitur_set)


# ----------------------------------------------------------------- LATIH & EVALUASI
OUT.mkdir(exist_ok=True)
hasil = []
for fitur_set, nama in [(FITUR_DASAR, "tanpa Pakan"), (FITUR, "dengan Pakan")]:
    for h in HORIZON:
        latih, uji = siapkan(df, h, fitur_set)
        m = XGBRegressor(**PARAM).fit(latih[fitur_set], latih["y"])
        p = m.predict(uji[fitur_set])
        y = uji["y"].values
        hasil.append(dict(model=nama, horizon=f"t+{h}", n_latih=len(latih), n_uji=len(uji),
                          MAE=np.mean(np.abs(y - p)), RMSE=np.sqrt(np.mean((y - p) ** 2)),
                          MAPE=np.mean(np.abs((y - p) / y)) * 100))

ringkas = pd.DataFrame(hasil)
print(ringkas.round(3).to_string(index=False))
print("\nRata-rata per skema:\n", ringkas.groupby("model")[["MAE", "RMSE", "MAPE"]].mean().round(3))

# ----------------------------------------------------------------- MODEL AKHIR (dengan Pakan)
# Dilatih hanya pada data latih (sama seperti model lama).
for h in HORIZON:
    latih, _ = siapkan(df, h, FITUR)
    m = XGBRegressor(**PARAM).fit(latih[FITUR], latih["y"])
    m.save_model(OUT / f"xgb_t{h}.json")

with open(OUT / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(dict(xgboost_version=xgb.__version__, fitur=FITUR, param=PARAM, horizon=HORIZON,
                   data_latih="Latih (282 baris bersih), fitur ditambah Pakan hari ini"), f, indent=1)
ringkas.to_csv(OUT / "perbandingan_tanpa_vs_dengan_pakan.csv", index=False)
print("\nSelesai. Salin isi", OUT, "ke folder model_xgb/ aplikasi Streamlit.")
