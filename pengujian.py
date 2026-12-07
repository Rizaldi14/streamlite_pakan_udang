"""Halaman Pengujian: membandingkan pakan AKTUAL dengan prediksi XGBoost dan PAKAN AKHIR (setelah koreksi fuzzy)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import muat_berkas as mb
import pipeline_pakan as pp

BASE = Path(__file__).parent
OPSIONAL = {"Tanggal": pd.NaT, "Pakan_Standar": np.nan, "Status_Panen": 0, "Persentase_Panen": 0.0, "Subset": "-"}


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p) / y) * 100)


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


@st.cache_data(show_spinner=False)
def bangun_hasil(df: pd.DataFrame, _model) -> pd.DataFrame:
    """Untuk setiap hari dasar (t): prediksi dari data hari t, dibandingkan dengan pakan aktual hari t+1.
    Koreksi fuzzy hanya diterapkan bila hari target adalah hari panen parsial (faktor = 1 pada hari lain)."""
    df = df.copy()
    for c, v in OPSIONAL.items():
        if c not in df.columns:
            df[c] = v
    df["Status_Panen"] = df["Status_Panen"].fillna(0)
    df["Persentase_Panen"] = df["Persentase_Panen"].fillna(0.0)
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    tgt = df.dropna(subset=["Pakan"])[["Pond", "Tanggal", "DOC", "Pakan", "Pakan_Standar", "Status_Panen", "Persentase_Panen", "Subset"]].copy()
    df = df.dropna(subset=pp.FITUR)          # hari dasar harus punya semua fitur
    t = tgt.copy()
    t["DOC"] = t["DOC"] - 1
    t = t.rename(columns={"Tanggal": "Tanggal_t", "Pakan": "Aktual", "Pakan_Standar": "FD_std", "Status_Panen": "Status_t",
                          "Persentase_Panen": "Panen_t", "Subset": "Subset_t"})
    kolom_dasar = list(dict.fromkeys(["Pond", "Tanggal", "DOC", "Pakan", "Subset"] + pp.FITUR))
    m = df[kolom_dasar].merge(t, on=["Pond", "DOC"], how="inner")
    if m.empty:
        return pd.DataFrame()
    pred = _model.predict(m[pp.FITUR])
    faktor = np.array([pp.faktor_koreksi(p, s) if st_ == 1 else 1.0
                       for p, s, st_ in zip(pred, m["Panen_t"], m["Status_t"])])
    out = pd.DataFrame({
        "Pond": m["Pond"].values, "Tanggal dasar": m["Tanggal"].values, "Tanggal target": m["Tanggal_t"].values,
        "DOC dasar": m["DOC"].values, "DOC target": m["DOC"].values + 1,
        "Pakan aktual (kg)": m["Aktual"].values, "Prediksi XGBoost (kg)": pred,
        "Panen target (%)": np.where(m["Status_t"].values == 1, m["Panen_t"].values, 0.0),
        "Faktor koreksi": faktor, "Pakan akhir (kg)": pred * faktor,
        "Persistensi (kg)": m["Pakan"].values, "F/D_std (kg)": m["FD_std"].values,
        "Subset dasar": m["Subset"].values, "Subset target": m["Subset_t"].values})
    out["Selisih (kg)"] = out["Pakan akhir (kg)"] - out["Pakan aktual (kg)"]
    out["Error (%)"] = out["Selisih (kg)"].abs() / out["Pakan aktual (kg)"] * 100
    return out


def _fmt_tgl(x) -> str:
    """Tanggal -> 'dd-mm-yyyy'; '-' bila tidak ada."""
    return "-" if pd.isna(x) else pd.Timestamp(x).strftime("%d-%m-%Y")


def _sig(d: pd.DataFrame) -> pd.Series:
    """Tanda pengenal baris (DOC, MBW, Biomassa, Pakan) untuk mencocokkan dengan data latih/uji skripsi."""
    f = d[["DOC", "MBW", "Biomassa", "Pakan"]].astype(float)
    return (f["DOC"].round().astype(int).astype(str) + "|" + f["MBW"].round(2).astype(str) + "|"
            + f["Biomassa"].round(1).astype(str) + "|" + f["Pakan"].round().astype(int).astype(str))


def tandai_subset(df: pd.DataFrame):
    """Berkas unggahan tanpa kolom Subset: tandai baris yang cocok dengan data latih ('Latih'), data uji skripsi ('Uji'),
    atau belum pernah dilihat model ('Baru'). Bila berkas sudah punya Subset Latih/Uji, dipakai apa adanya."""
    if "Subset" in df.columns and df["Subset"].isin(["Latih", "Uji"]).any():
        return df, None
    ref = pd.read_csv(BASE / "data_pengujian.csv")
    latih, uji = set(_sig(ref[ref["Subset"] == "Latih"])), set(_sig(ref[ref["Subset"] == "Uji"]))
    d = df.dropna(subset=["DOC", "MBW", "Biomassa", "Pakan"]).copy()
    sig = _sig(d)
    df = df.copy()
    df["Subset"] = "Baru"
    df.loc[d.index[sig.isin(uji).values], "Subset"] = "Uji"
    df.loc[d.index[sig.isin(latih).values], "Subset"] = "Latih"
    return df, df["Subset"].value_counts().to_dict()


def _ringkas(d, kolom_pred):
    y = d["Pakan aktual (kg)"]
    return dict(MAPE=mape(y, d[kolom_pred]), RMSE=rmse(y, d[kolom_pred]), MAE=mae(y, d[kolom_pred]))


def tampil(model):
    st.title("🧪 Pengujian: Pakan Aktual vs Prediksi")
    st.markdown(
        "Halaman ini membandingkan **pakan aktual** (yang benar-benar diberikan) dengan **prediksi XGBoost** dan "
        "**pakan akhir** (prediksi XGBoost setelah koreksi fuzzy pada hari panen parsial). "
        "Dasarnya: ambil data suatu hari (t), prediksi pakan hari berikutnya (t+1), lalu cocokkan dengan pakan aktual pada hari tersebut."
    )

    sumber = st.radio("Sumber data pengujian",
                      ["Data bawaan (dataset skripsi, 5 kolam)", "Unggah berkas sendiri (CSV/Excel berisi pakan aktual)"],
                      horizontal=True)
    if sumber.startswith("Data bawaan"):
        df = pd.read_csv(BASE / "data_pengujian.csv")
        bawaan = True
    else:
        st.caption("Menerima Excel (.xlsx/.xlsm/.xls) dan CSV. Kolom yang dibutuhkan: " + mb.CONTOH_NAMA +
                   ". Kolom opsional: Pakan_Standar, Status_Panen, Persentase_Panen, Subset. Berkas harus mencakup hari "
                   "setelah hari dasar (pakan aktual diambil dari kolom Pakan pada baris DOC+1).")
        f = st.file_uploader("Unggah berkas", type=["xlsx", "xlsm", "xls", "csv", "txt", "tsv"], key="uji_file")
        if f is None:
            st.info("Unggah berkas untuk memulai, atau pilih data bawaan.")
            return
        try:
            lembar = mb.baca(f)
        except mb.BerkasError as e:
            st.error(str(e))
            return
        valid = mb.lembar_valid(lembar)
        if not valid:
            st.error(mb.pesan_kolom_kurang(lembar))
            return
        nama = valid[0]
        if len(valid) > 1:
            nama = st.selectbox("Sheet yang dipakai", valid, index=valid.index(mb.lembar_default(valid)), key="uji_sheet")
        df = lembar[nama][0]
        df, hitung = tandai_subset(df)
        if hitung:
            st.info("Pencocokan otomatis dengan data skripsi: "
                    + ", ".join(f"{v} baris {k.lower()}" for k, v in hitung.items())
                    + ". Baris 'latih' sudah pernah dipakai melatih model (hasilnya cenderung terlalu bagus); "
                      "'uji' dan 'baru' adalah data yang tidak dipakai melatih.")
        bawaan = False

    hasil = bangun_hasil(df, model)
    if hasil.empty:
        st.warning("Tidak ada pasangan hari dasar dan hari target pada data ini (butuh minimal 2 hari berurutan per kolam).")
        return

    tab_a, tab_b, tab_c = st.tabs(["Satu kolam & satu hari", "Seluruh data uji", "Cara membaca"])

    # ------------------------------------------------------------------ A
    with tab_a:
        c1, c2 = st.columns(2)
        pond = c1.selectbox("Kolam", sorted(hasil["Pond"].unique()), key="uji_pond")
        hp = hasil[hasil["Pond"] == pond].sort_values("DOC dasar")
        pilihan = [int(x) for x in hp["DOC dasar"]]
        # bawaan: hari dasar terakhir yang berada di data uji (bukan data latih)
        uji_ok = [int(r["DOC dasar"]) for _, r in hp.iterrows()
                  if r["Subset dasar"] in ("Uji", "Baru") and r["Subset target"] in ("Uji", "Baru")] or pilihan
        tgl_dasar = dict(zip(hp["DOC dasar"].astype(int), hp["Tanggal dasar"].map(_fmt_tgl)))
        doc = c2.selectbox("Hari dasar (DOC) yang diprediksi dari", pilihan,
                           index=pilihan.index(uji_ok[-1]), key="uji_doc",
                           format_func=lambda x: f"{x}  ({tgl_dasar[x]})" if tgl_dasar[x] != "-" else str(x),
                           help="Prediksi dibuat dari data pada DOC ini, lalu dibandingkan dengan pakan aktual DOC+1.")
        d = hp[hp["DOC dasar"] == doc]
        r = d.iloc[0]
        if r["Subset dasar"] == "Latih" or r["Subset target"] == "Latih":
            st.warning("Data pada pilihan ini termasuk **data latih** (sudah pernah dilihat model). "
                       "Untuk pengujian yang adil, pilih hari dasar yang tergolong data uji (DOC besar pada kolam tersebut).")
        tampil_tab = pd.DataFrame({
            "Tanggal": [_fmt_tgl(r["Tanggal target"])],
            "DOC target": [int(r["DOC target"])],
            "Pakan aktual (kg)": [r["Pakan aktual (kg)"]],
            "Prediksi XGBoost (kg)": [r["Prediksi XGBoost (kg)"]],
            "Panen (%)": [r["Panen target (%)"]],
            "Faktor koreksi": [r["Faktor koreksi"]],
            "Pakan akhir (kg)": [r["Pakan akhir (kg)"]],
            "Selisih akhir − aktual (kg)": [r["Selisih (kg)"]],
            "Error (%)": [r["Error (%)"]]})
        st.dataframe(tampil_tab.style.format({
            "Pakan aktual (kg)": "{:.1f}", "Prediksi XGBoost (kg)": "{:.1f}", "Panen (%)": "{:.2f}",
            "Faktor koreksi": "{:.4f}", "Pakan akhir (kg)": "{:.1f}", "Selisih akhir − aktual (kg)": "{:+.1f}",
            "Error (%)": "{:.1f}"}), hide_index=True, width="stretch")

        e_x = abs(r["Prediksi XGBoost (kg)"] - r["Pakan aktual (kg)"]) / r["Pakan aktual (kg)"] * 100
        m1, m2, m3 = st.columns(3)
        m1.metric("Pakan aktual", f"{r['Pakan aktual (kg)']:.1f} kg")
        m2.metric("Error XGBoost", f"{e_x:.2f}%")
        m3.metric("Error pakan akhir", f"{r['Error (%)']:.2f}%")
        st.caption(f"Pond {pond}, hari dasar DOC {int(doc)} ({_fmt_tgl(r['Tanggal dasar'])}) → "
                   f"hari target DOC {int(r['DOC target'])} ({_fmt_tgl(r['Tanggal target'])}). "
                   "Pada hari tanpa panen parsial, pakan akhir = prediksi XGBoost (faktor 1).")

        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        xs, w = np.arange(1), 0.25
        for i, (k, nm, wr) in enumerate([("Pakan aktual (kg)", "Pakan aktual", "#222"),
                                         ("Prediksi XGBoost (kg)", "Prediksi XGBoost", "#2a6fb5"),
                                         ("Pakan akhir (kg)", "Pakan akhir (setelah fuzzy)", "#c8601a")]):
            ax.bar(xs + (i - 1) * w, [r[k]], w, label=nm, color=wr)
        ax.set_xticks(xs); ax.set_xticklabels([f"Pond {pond}\nDOC {int(r['DOC target'])}\n{_fmt_tgl(r['Tanggal target'])}"])
        ax.set_ylabel("Pakan (kg/hari)"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, loc="lower right")
        st.pyplot(fig, width="content"); plt.close(fig)

    # ------------------------------------------------------------------ B
    with tab_b:
        ada_subset = (hasil["Subset dasar"] != "-").any()
        c1, c2 = st.columns(2)
        if ada_subset:
            cakupan = c1.selectbox("Data yang diuji", ["Data uji/baru saja (tidak dipakai melatih)", "Semua data"], key="uji_cakupan")
        else:
            cakupan = "Semua data"
            c1.caption("Berkas tidak punya kolom Subset, sehingga semua baris diuji (model mungkin pernah melihat sebagian data ini).")
        pilih_pond = c2.selectbox("Kolam", ["Semua"] + list(sorted(hasil["Pond"].unique())), key="uji_pond_b")

        u = hasil.copy()
        if cakupan.startswith("Data uji"):
            u = u[u["Subset dasar"].isin(["Uji", "Baru"]) & u["Subset target"].isin(["Uji", "Baru"])]
        if pilih_pond != "Semua":
            u = u[u["Pond"] == pilih_pond]
        if u.empty:
            st.warning("Tidak ada data untuk pilihan ini.")
        else:
            baris_r = {"Pakan akhir (hybrid)": _ringkas(u, "Pakan akhir (kg)"),
                       "Prediksi XGBoost": _ringkas(u, "Prediksi XGBoost (kg)"),
                       "Persistensi": _ringkas(u, "Persistensi (kg)")}
            u_fd = u.dropna(subset=["F/D_std (kg)"])
            if len(u_fd):
                baris_r["F/D_std"] = _ringkas(u_fd, "F/D_std (kg)")
            ringkas = pd.DataFrame(baris_r).T
            ringkas.columns = ["MAPE (%)", "RMSE (kg)", "MAE (kg)"]
            st.markdown(f"**Ringkasan akurasi** (n = {len(u)} pasang prediksi–aktual)")
            st.dataframe(ringkas.style.format("{:.2f}"), width="stretch")

            # grafik aktual vs prediksi sepanjang waktu (satu kolam)
            st.markdown("**Grafik pakan aktual vs prediksi sepanjang periode uji**")
            gp = st.selectbox("Kolam untuk grafik", sorted(u["Pond"].unique()), key="uji_gp")
            gu = u[u["Pond"] == gp].sort_values("DOC target")
            fig, ax = plt.subplots(figsize=(10, 3.8))
            ax.plot(gu["DOC target"], gu["Pakan aktual (kg)"], "o-", color="#222", ms=4, lw=1.8, label="Pakan aktual")
            ax.plot(gu["DOC target"], gu["Prediksi XGBoost (kg)"], "--", color="#2a6fb5", lw=1.4, label="Prediksi XGBoost")
            ax.plot(gu["DOC target"], gu["Pakan akhir (kg)"], "-", color="#c8601a", lw=1.6, label="Pakan akhir (setelah fuzzy)")
            pn = gu[gu["Panen target (%)"] > 0]
            ax.plot(pn["DOC target"], pn["Pakan aktual (kg)"], "o", color="red", ms=8, mfc="none", label="Hari panen parsial")
            ax.set_xlabel("DOC target"); ax.set_ylabel("Pakan (kg/hari)"); ax.grid(alpha=.3)
            ax.set_title(f"Pond {gp}", fontsize=10)
            ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=9)
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)

            st.download_button("Unduh rincian pengujian (CSV)", u.to_csv(index=False), "rincian_pengujian.csv", "text/csv")

    # ------------------------------------------------------------------ C
    with tab_c:
        st.markdown("""
**Istilah**
- **Pakan aktual**: pakan yang benar-benar diberikan pada hari target (kolom `Pakan` pada baris DOC+1).
- **Prediksi XGBoost**: pakan hari target yang diprediksi dari data hari dasar (t).
- **Pakan akhir**: prediksi XGBoost × faktor koreksi fuzzy. Faktor hanya ≠ 1 pada hari panen parsial; pada hari lain pakan akhir = prediksi XGBoost.
- **Selisih** = pakan akhir − pakan aktual (positif = terlalu banyak, negatif = kurang). **Error (%)** = |selisih| ÷ aktual × 100.

**Ukuran akurasi**
- **MAPE** = (100 ÷ n) · Σ |aktual − prediksi| ÷ aktual
- **RMSE** = √( (1 ÷ n) · Σ (aktual − prediksi)² )
- **MAE** = (1 ÷ n) · Σ |aktual − prediksi|

**Pembanding**: *Persistensi* (menyalin pakan hari dasar) dan *F/D_std* (pakan standar program tambak).

**Memakai untuk periode ke depan (pemakaian nyata)**
1. Hari ini: di halaman *Prediksi ke depan*, isi data kolam lalu tekan **Prediksi Pakan**. Simpan tabel rekomendasi (tombol unduh CSV).
2. Setelah hari target berlalu, catat pakan yang sebenarnya diberikan, lalu unggah data hariannya di halaman ini (*Unggah berkas sendiri*).
3. Aplikasi menyandingkan pakan aktual dengan pakan akhir dan menghitung MAPE serta RMSE.
""")