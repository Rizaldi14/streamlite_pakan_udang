import io
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import pipeline_pakan as pp
import muat_berkas as mb

BASE = Path(__file__).parent
st.set_page_config(page_title="Rekomendasi Pakan Udang Vannamei", page_icon="🦐", layout="wide")


@st.cache_resource
def model():
    return pp.muat_model()


@st.cache_data(show_spinner=False)
def muat_dataset():
    """Data harian bersih (ada kolom Tanggal) untuk memilih hari dasar berdasarkan tanggal. None bila berkas tidak ada."""
    try:
        d = pd.read_excel(BASE / "dataset_5_kolam.xlsx", sheet_name="Data_Bersih")
        d["Tanggal"] = pd.to_datetime(d["Tanggal"]).dt.date
        return d.dropna(subset=["Pond", "Tanggal", "DOC"] + list(pp.FITUR))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def muat_populasi():
    """Populasi aktual pada hari panen parsial (populasi_panen.csv). None bila berkas tidak ada."""
    try:
        return pd.read_csv(BASE / "populasi_panen.csv").set_index(["Pond", "DOC"])
    except Exception:
        return None


def _pop(v):
    """Angka populasi; teks berformat Indonesia seperti '235.889' dibaca 235889."""
    if v is None:
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    t = str(v).strip().replace(" ", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
        t = t.replace(".", "")
    return mb._ke_angka(t)


def info_target(r):
    """Persentase panen, tonase, dan populasi aktual pada hari target (baris DOC+1) bila tersedia di data; selain itu None."""
    if r is None:
        return None
    def g(k, f=mb._ke_angka):
        if k not in r.index:
            return None
        v = f(r[k])
        return None if pd.isna(v) else float(v)
    return dict(persen=g("Persentase_Panen"), tonase=g("Tonase_Panen"),
                sebelum=g("Populasi_Sebelum_Panen", _pop), dipanen=g("Populasi_Dipanen", _pop),
                sisa=g("Populasi_Sisa_Panen", _pop))


LUAS = {2: 2500, 4: 2500, 7: 2500, 8: 2500, 9: 2500}
AWAL = dict(DOC=88, MBW=21, Size=49, Biomassa=3150, Luas=2500, pH_Pagi=8.0, pH_Siang=8.5, Suhu_Pagi=27, Suhu_Siang=28, Pakan=94)

# ------------------------------------------------------------------ KETERANGAN FITUR
KET = {
    'DOC': ("DOC – umur budidaya (hari)",
            "Day of Culture: umur budidaya udang dihitung sejak hari tebar benur. DOC 88 berarti udang sudah dipelihara 88 hari."),
    'MBW': ("MBW – bobot rata-rata udang (g)",
            "Mean Body Weight: bobot rata-rata seekor udang hasil sampling, dalam gram."),
    'Size': ("Size – jumlah ekor per kg",
             "Banyaknya ekor udang dalam 1 kg. Makin besar udang, makin kecil angkanya (Size ≈ 1000 ÷ MBW)."),
    'Biomassa': ("Biomassa – total berat udang (kg)",
                 "Perkiraan total berat seluruh udang yang hidup di kolam."),
    'Luas': ("Luas kolam (m²)",
             "Luas permukaan kolam. Bersama biomassa dipakai untuk menghitung kepadatan udang (biomassa ÷ luas)."),
    'pH_Pagi': ("pH pagi – keasaman air",
                "Derajat keasaman air kolam yang diukur pada pagi hari."),
    'pH_Siang': ("pH siang – keasaman air",
                 "Derajat keasaman air kolam yang diukur pada siang hari."),
    'Suhu_Pagi': ("Suhu pagi – air kolam (°C)",
                  "Suhu air kolam yang diukur pada pagi hari."),
    'Suhu_Siang': ("Suhu siang – air kolam (°C)",
                   "Suhu air kolam yang diukur pada siang hari."),
    'Pakan': ("Pakan hari ini (kg)",
              "Total pakan yang diberikan pada hari DOC di atas (satu hari penuh), dalam kilogram. Menjadi dasar prediksi pakan hari berikutnya."),
}
KET_PERSEN = ("Persentase populasi udang yang dipanen sebagian pada hari target (hari berikutnya, DOC + 1). "
              "Isi 0 jika tidak ada rencana panen. Koreksi fuzzy hanya diterapkan bila nilainya lebih dari 0.")

# ------------------------------------------------------------------ SIDEBAR
sb = st.sidebar
halaman = sb.radio("Halaman", ["🔮 Prediksi ke depan", "🧪 Pengujian: aktual vs prediksi"])
if halaman.startswith("🧪"):
    import pengujian
    pengujian.tampil(model())
    st.stop()
sb.divider()
sb.header("Panel Masukan")
mode = sb.radio("Mode masukan", ["Input manual", "Unggah berkas (CSV/Excel)"])
nilai, pond, siap, tgl_info, tgt_info = {}, None, True, None, None
with sb.expander("ℹ️ Keterangan istilah / fitur"):
    for _k in pp.FITUR:
        st.markdown(f"**{KET[_k][0]}**  \n{KET[_k][1]}")

if mode == "Input manual":
    pond = sb.selectbox("Kolam (Pond)", [2, 4, 7, 8, 9])
    data_set, baris = muat_dataset(), None
    if data_set is not None:
        pakai_tgl = sb.toggle("Pilih tanggal dari dataset", value=True,
                              help="Aktif: nilai masukan terisi otomatis dari data harian pada tanggal yang dipilih (bisa diubah manual). "
                                   "Nonaktif: isi semua nilai sendiri.")
        if pakai_tgl:
            dk = data_set[data_set["Pond"] == pond].sort_values("Tanggal")
            if dk.empty:
                sb.warning(f"Kolam {pond} tidak ada di dataset.")
            else:
                awal_tgl = dk[dk["DOC"] == AWAL['DOC']]["Tanggal"]
                tgl = sb.date_input("Tanggal data (hari dasar)", key=f"tgl_{pond}", format="DD/MM/YYYY",
                                    value=awal_tgl.iloc[0] if len(awal_tgl) else dk["Tanggal"].max(),
                                    min_value=dk["Tanggal"].min(), max_value=dk["Tanggal"].max(),
                                    help="Hanya tanggal yang ada pada dataset kolam ini. Prediksi dibuat untuk hari berikutnya (t+1).")
                cocok = dk[dk["Tanggal"] == tgl]
                if cocok.empty:
                    sb.warning("Tanggal ini tidak ada pada dataset kolam tersebut. Pilih tanggal lain.")
                else:
                    baris = cocok.iloc[0]
                    tgl_t = tgl + pd.Timedelta(days=1)
                    sb.caption(f"DOC {int(baris['DOC'])} → target: {tgl_t:%d/%m/%Y} (DOC {int(baris['DOC']) + 1})")

    # MBW, Size, dan Biomassa ditampilkan sebagai bilangan bulat (tanpa koma)
    _INT = ('DOC', 'MBW', 'Size', 'Biomassa', 'Luas', 'Suhu_Pagi', 'Suhu_Siang', 'Pakan')
    _FMT = {'pH_Pagi': "%.1f", 'pH_Siang': "%.1f"}

    def _in(wadah, k, awal, step):
        """number_input; bila tanggal dipilih, nilai awal diambil dari dataset (kunci widget ikut tanggal agar ter-reset)."""
        if baris is None:
            kw = dict(format=_FMT[k]) if k in ('pH_Pagi', 'pH_Siang') else {}
            return wadah.number_input(KET[k][0], value=awal, step=step, help=KET[k][1], key=f"{k}_{pond}_manual", **kw)
        if k in _INT:
            v, st_, kw = int(round(float(baris[k]))), step, {}
        else:
            v, st_, kw = float(baris[k]), float(step), dict(format=_FMT[k])
        return wadah.number_input(KET[k][0], value=v, step=st_, help=KET[k][1], key=f"{k}_{pond}_{tgl}", **kw)

    c1, c2 = sb.columns(2)
    nilai['DOC'] = _in(c1, 'DOC', AWAL['DOC'], 1)
    nilai['MBW'] = _in(c2, 'MBW', AWAL['MBW'], 1)
    c1, c2 = sb.columns(2)
    nilai['Size'] = _in(c1, 'Size', AWAL['Size'], 1)
    nilai['Biomassa'] = _in(c2, 'Biomassa', AWAL['Biomassa'], 1)
    nilai['Luas'] = _in(sb, 'Luas', LUAS[pond], 100)
    c1, c2 = sb.columns(2)
    nilai['pH_Pagi'] = _in(c1, 'pH_Pagi', AWAL['pH_Pagi'], 0.1)
    nilai['pH_Siang'] = _in(c2, 'pH_Siang', AWAL['pH_Siang'], 0.1)
    c1, c2 = sb.columns(2)
    nilai['Suhu_Pagi'] = _in(c1, 'Suhu_Pagi', AWAL['Suhu_Pagi'], 1)
    nilai['Suhu_Siang'] = _in(c2, 'Suhu_Siang', AWAL['Suhu_Siang'], 1)
    if 'Pakan' in pp.FITUR:
        nilai['Pakan'] = _in(sb, 'Pakan', AWAL['Pakan'], 1)
    if baris is not None and int(nilai['DOC']) == int(baris['DOC']):
        tgl_info = tgl
        _rt = dk[dk["DOC"] == int(baris['DOC']) + 1]
        if len(_rt):
            _rt = _rt.iloc[0].copy()
            _pd = muat_populasi()
            if _pd is not None and (pond, int(_rt["DOC"])) in _pd.index:
                for _k, _v in _pd.loc[(pond, int(_rt["DOC"]))].items():
                    _rt[_k] = _v
            tgt_info = info_target(_rt)
else:
    _t = pd.read_csv(BASE / "contoh_data_harian.csv").head(3)
    for _k in pp.KOLOM_BERKAS:
        if _k not in _t.columns:
            _t[_k] = ""          # kolom baru (mis. Pakan) dikosongkan, diisi pengguna
    templat = _t[pp.KOLOM_BERKAS].to_csv(index=False)
    sb.download_button("Unduh templat CSV", templat, "templat_data_harian.csv", "text/csv")
    f = sb.file_uploader("Unggah berkas data harian (Excel atau CSV)",
                         type=["xlsx", "xlsm", "xls", "csv", "txt", "tsv"],
                         help="Menerima file Excel (.xlsx/.xlsm/.xls) dan CSV. Jika Excel berisi banyak sheet, "
                              "sheet yang memuat kolom wajib dipilih otomatis. Nama kolom boleh sedikit berbeda "
                              "(mis. 'pH Pagi', 'Kolam').")
    err_berkas = None
    if f is not None:
        try:
            lembar = mb.baca(f)
        except mb.BerkasError as e:
            err_berkas = str(e)
        else:
            valid = mb.lembar_valid(lembar)
            if not valid:
                err_berkas = mb.pesan_kolom_kurang(lembar)
            else:
                nama = valid[0]
                if len(valid) > 1:
                    nama = sb.selectbox("Sheet yang dipakai", valid, index=valid.index(mb.lembar_default(valid)))
                df = lembar[nama][0]
                pond = sb.selectbox("Kolam pada berkas", sorted(df["Pond"].unique()))
                lengkap = mb.baris_lengkap(df, pond)
                if lengkap.empty:
                    kosong = mb.kolom_bermasalah(df, pond)
                    err_berkas = (f"Kolam {pond}: tidak ada baris dengan data lengkap. "
                                  + (f"Pada baris terakhir kolom berikut kosong atau bukan angka: {', '.join(kosong)}."
                                     if kosong else "Periksa isi kolom fitur."))
                else:
                    opsi_doc = [int(d) for d in lengkap["DOC"]]
                    doc_pilih = sb.selectbox("Hari dasar (DOC)", opsi_doc, index=len(opsi_doc) - 1,
                                             help="Prediksi dibuat dari data pada DOC ini. Bawaan: hari terakhir yang datanya lengkap.")
                    baris = lengkap[lengkap["DOC"] == doc_pilih].iloc[-1]
                    nilai = {k: float(baris[k]) for k in pp.FITUR}
                    _rt = df[(df["Pond"] == pond) & (df["DOC"] == doc_pilih + 1)]
                    tgt_info = info_target(_rt.iloc[-1]) if len(_rt) else None
                    doc_akhir = df[df["Pond"] == pond]["DOC"].max()
                    if doc_akhir > opsi_doc[-1] and doc_pilih == opsi_doc[-1]:
                        sb.warning(f"Baris DOC {int(doc_akhir)} tidak lengkap, sehingga dipakai DOC {doc_pilih} "
                                   "(hari terakhir yang datanya lengkap).")
                    else:
                        sb.info(f"Data kolam {pond}: DOC {doc_pilih}")
    else:
        err_berkas = "Unggah berkas data harian terlebih dahulu."
    if err_berkas:
        siap = False

sb.divider()
sb.subheader("Rencana Panen Parsial")
if siap and tgt_info and tgt_info["persen"] is not None:
    panen = sb.number_input("Persentase panen parsial pada hari target (%)", value=float(tgt_info["persen"]), step=1.0,
                            format="%.2f", help=KET_PERSEN,
                            key=f"panen_{mode}_{pond}_{int(nilai['DOC'])}")
    sb.caption("Terisi dari dataset untuk hari target"
               + (f" (panen {tgt_info['persen']:.2f}%)." if tgt_info["persen"] > 0 else " (tidak ada panen)."))
else:
    panen = sb.number_input("Persentase panen parsial pada hari target (%)", value=17, step=1, help=KET_PERSEN)
tombol = sb.button("Prediksi Pakan", type="primary", width="stretch")

# ------------------------------------------------------------------ UTAMA
st.title("🦐 Sistem Rekomendasi Pakan Udang Vannamei")
st.caption("Hybrid XGBoost – Fuzzy Logic | prediksi pakan untuk hari berikutnya (t+1) dengan koreksi saat panen parsial")

if mode != "Input manual" and not siap:
    st.warning(err_berkas)

errors = pp.validasi(nilai, panen) if siap else []
for e in errors:
    st.error(e)

if tombol and siap and not errors:
    doc0 = int(nilai['DOC'])
    doc_t = doc0 + 1
    pred = pp.prediksi_besok(model(), nilai)
    faktor_t = pp.faktor_koreksi(pred, panen) if panen > 0 else 1.0
    final = pred * faktor_t
    dp = pp.dampak_panen(nilai['Biomassa'], nilai['Size'], panen, pp.TEBAR.get(pond))
    if panen > 0 and tgt_info and tgt_info["sebelum"]:
        # populasi aktual dari dataset pada hari panen (bukan perkiraan Biomassa x Size)
        sebelum = tgt_info["sebelum"]
        sama = (tgt_info["persen"] is not None and abs(panen - tgt_info["persen"]) < 0.005
                and tgt_info["dipanen"] is not None)
        dipanen = tgt_info["dipanen"] if sama else sebelum * panen / 100
        mbw_p = (tgt_info["tonase"] * 1000 / tgt_info["dipanen"]
                 if tgt_info["tonase"] and tgt_info["dipanen"] else float(nilai['MBW']))
        bio_s, bio_p = sebelum * mbw_p / 1000, dipanen * mbw_p / 1000
        dp = dict(pop_sebelum=sebelum, pop_panen=dipanen, pop_sesudah=sebelum - dipanen,
                  bio_sebelum=bio_s, bio_panen=bio_p, bio_sesudah=bio_s - bio_p, dibatasi=False, aktual=True)
    _tgl = ({"Tanggal data": f"{tgl_info:%d/%m/%Y}",
             "Tanggal target": f"{tgl_info + pd.Timedelta(days=1):%d/%m/%Y}"} if tgl_info else {})
    tab_df = pd.DataFrame([{**_tgl, "DOC target": doc_t, "Prediksi XGBoost (kg)": round(pred, 2),
                            "Panen parsial (%)": f"{float(panen):.2f}" if panen > 0 else "-",
                            "Faktor koreksi": round(faktor_t, 4), "XGBoost-Fuzzy akhir (kg)": round(final, 2),
                            "Populasi sebelum panen (ekor)": round(dp['pop_sebelum']),
                            "Populasi dipanen (ekor)": round(dp['pop_panen']),
                            "Populasi sesudah panen (ekor)": round(dp['pop_sesudah']),
                            "Biomassa sebelum panen (kg)": round(dp['bio_sebelum'], 2),
                            "Biomassa dipanen (kg)": round(dp['bio_panen'], 2),
                            "Biomassa sesudah panen (kg)": round(dp['bio_sesudah'], 2)}])

    _tg = f", {tgl_info:%d/%m/%Y}" if tgl_info else ""
    st.subheader(f"Hasil untuk Pond {pond} (data DOC {doc0}{_tg}) – rekomendasi pakan DOC {doc_t}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Prediksi XGBoost", f"{pred:.1f} kg")
    m2.metric("Faktor koreksi fuzzy", f"{faktor_t:.3f}")
    m3.metric("Pakan akhir (rekomendasi)", f"{final:.1f} kg", delta=f"{final - pred:.1f} kg dari XGBoost", delta_color="off")

    t1, t2, t3, t6, t5, t4 = st.tabs(["Grafik", "Tabel rekomendasi", "Detail koreksi fuzzy", "Populasi & biomassa panen",
                                      "Akurasi model", "Tentang model"])
    with t1:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        xs, w = np.arange(1), 0.35
        ax.bar(xs - w / 2, [pred], w, color="#2a6fb5", label="Prediksi XGBoost")
        ax.bar(xs + w / 2, [final], w, color="#c8601a", label="Pakan akhir (setelah koreksi fuzzy)")
        ax.set_xticks(xs); ax.set_xticklabels([f"Pond {pond}\nDOC {doc_t}"])
        ax.set_ylabel("Pakan (kg/hari)"); ax.grid(axis="y", alpha=.3); ax.legend(loc="lower right", fontsize=8)
        ax.set_title("Rekomendasi pakan pada hari target")
        st.pyplot(fig, width="content"); plt.close(fig)
    with t2:
        st.markdown(f"**Rekomendasi pakan untuk hari berikutnya (DOC {doc_t})**")
        st.dataframe(tab_df, hide_index=True, width="stretch")
        st.download_button("Unduh tabel (CSV)", tab_df.to_csv(index=False), f"rekomendasi_pakan_pond{pond}_doc{doc_t}.csv",
                           "text/csv", on_click="ignore")
        st.caption("Ini prediksi untuk hari berikutnya, sehingga pakan aktualnya belum ada. Setelah hari tersebut berlalu, "
                   "bandingkan dengan pakan aktual di halaman **🧪 Pengujian: aktual vs prediksi** (menu Halaman di panel kiri).")
    with t3:
        st.markdown(
            "**Apa fungsi koreksi fuzzy?** Pada hari panen parsial, jumlah udang di kolam berkurang sehingga "
            "kebutuhan pakan ikut turun. XGBoost belum memperhitungkan rencana panen, maka hasilnya dikalikan "
            "**faktor koreksi** (0,40 – 1,00) dari sistem fuzzy Mamdani. Faktor = 1 berarti tidak ada potongan.")
        with st.expander("📘 Cara kerja & keterangan istilah fuzzy"):
            st.markdown("""
**Empat langkah perhitungan**
1. **Fuzzifikasi**: prediksi XGBoost (kg) dan persentase panen diubah menjadi derajat keanggotaan **μ** (0–1) pada tiap himpunan.
2. **Evaluasi aturan** (9 aturan JIKA–MAKA): kekuatan tiap aturan **α** = nilai terkecil (MIN, operator DAN) dari dua μ yang terlibat.
3. **Agregasi**: kurva keluaran dari semua aturan digabung dengan nilai terbesar (MAX).
4. **Defuzzifikasi** *Centroid of Area* (**CoA**): titik berat kurva gabungan menjadi satu angka, yaitu faktor koreksi.

**Istilah**
- **μ (derajat keanggotaan)**: seberapa besar suatu nilai termasuk dalam himpunan (0 = tidak termasuk, 1 = termasuk penuh).
- **α (kekuatan aturan)**: seberapa kuat sebuah aturan berlaku; aturan dengan α = 0 tidak aktif.
- **PK / PM / PB (keluaran)**: besarnya potongan pakan, yaitu **P**otongan **K**ecil, **M**oderat, dan **B**esar.
- **Pakan akhir** = prediksi XGBoost × faktor koreksi.
""")
            st.markdown("**Himpunan fuzzy yang dipakai**")
            st.dataframe(pd.DataFrame([
                ("Prediksi XGBoost (kg)", "RENDAH", "0 – 75 (puncak 55)"),
                ("Prediksi XGBoost (kg)", "NORMAL", "65 – 115 (puncak 90)"),
                ("Prediksi XGBoost (kg)", "TINGGI", "mulai 105, penuh di 125"),
                ("Persentase panen (%)", "KECIL", "0 – 20 (puncak 10)"),
                ("Persentase panen (%)", "SEDANG", "15 – 45 (puncak 30)"),
                ("Persentase panen (%)", "BESAR", "mulai 40, penuh di 60"),
                ("Faktor koreksi (keluaran)", "PK – potongan kecil", "0,80 – 1,00 (puncak 0,90)"),
                ("Faktor koreksi (keluaran)", "PM – potongan moderat", "0,60 – 0,85 (puncak 0,725)"),
                ("Faktor koreksi (keluaran)", "PB – potongan besar", "0,40 – 0,65 (pusat 0,525)"),
            ], columns=["Variabel", "Himpunan", "Rentang"]), hide_index=True, width="stretch")
            st.markdown("**Sembilan aturan (JIKA prediksi … DAN panen … MAKA faktor …)**")
            aktif = {r[0] for r in pp.aturan_aktif(pred, panen)} if panen > 0 else set()
            st.dataframe(pd.DataFrame([(i + 1, x, y, z, "✓" if (i + 1) in aktif else "")
                                       for i, (x, y, z) in enumerate(pp.ATURAN)],
                                      columns=["Aturan", "Jika prediksi", "dan panen", "maka faktor", "Aktif sekarang"]),
                         hide_index=True, width="stretch")
        if panen > 0:
            pre, pan = pp.derajat(pred, panen)
            a, b = st.columns(2)
            a.markdown("**Derajat keanggotaan prediksi XGBoost**")
            a.dataframe(pd.DataFrame({"μ": pre}).round(4).style.format("{:.4f}"), width="stretch")
            b.markdown("**Derajat keanggotaan panen parsial**")
            b.dataframe(pd.DataFrame({"μ": pan}).round(4).style.format("{:.4f}"), width="stretch")
            st.markdown("**Aturan yang aktif**")
            ra = pp.aturan_aktif(pred, panen)
            st.dataframe(pd.DataFrame(ra, columns=["Aturan", "Jika prediksi", "dan panen", "maka faktor", "α"])
                         .style.format({"α": "{:.4g}"}), hide_index=True, width="stretch")
            st.success(f"Faktor koreksi hasil defuzzifikasi (CoA) = {pp.faktor_koreksi(pred, panen):.5f}")
            fk = pp.faktor_koreksi(pred, panen)
            st.caption(f"Artinya pakan pada hari panen (DOC {doc_t}) dikurangi sekitar {(1 - fk) * 100:.1f}% dari prediksi XGBoost: "
                       f"{pred:.1f} kg × {fk:.4f} = {pred * fk:.1f} kg.")
            alpha, agregat = pp.agregasi(pred, panen)
            fig, ax = plt.subplots(figsize=(8, 3.6))
            for nm, mu, w in [("PK", pp.MU_PK, "#4a7c2f"), ("PM", pp.MU_PM, "#c8601a"), ("PB", pp.MU_PB, "#2a6fb5")]:
                ax.plot(pp.Z, mu, color=w, lw=1, alpha=.6, label=f"{nm} (α = {alpha[nm]:.3f})")
            ax.fill_between(pp.Z, agregat, color="#999", alpha=.35, label="Hasil agregasi (MAX)")
            ax.axvline(fk, color="red", ls="--", lw=1.5, label=f"Titik berat (CoA) = {fk:.4f}")
            ax.set_xlabel("Faktor koreksi"); ax.set_ylabel("μ"); ax.set_ylim(0, 1.05)
            ax.grid(alpha=.3)
            ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
            fig.tight_layout()
            st.pyplot(fig); plt.close(fig)
        else:
            st.info("Tidak ada panen parsial, sehingga faktor koreksi = 1,0000.")
    with t6:
        if panen > 0:
            st.markdown(f"**Perkiraan populasi dan biomassa pada hari panen parsial (DOC {doc_t})**, dengan panen {float(panen):g}%.")
        else:
            st.info("Tidak ada panen parsial (0%), sehingga populasi dan biomassa sebelum dan sesudah panen sama.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Populasi sebelum panen", f"{dp['pop_sebelum']:,.0f} ekor".replace(",", "."))
        c2.metric("Populasi dipanen", f"{dp['pop_panen']:,.0f} ekor".replace(",", "."))
        c3.metric("Populasi sesudah panen", f"{dp['pop_sesudah']:,.0f} ekor".replace(",", "."))
        c1, c2, c3 = st.columns(3)
        c1.metric("Biomassa sebelum panen", f"{dp['bio_sebelum']:,.1f} kg".replace(",", "X").replace(".", ",").replace("X", "."))
        c2.metric("Biomassa dipanen (tonase)", f"{dp['bio_panen']:,.1f} kg".replace(",", "X").replace(".", ",").replace("X", "."))
        c3.metric("Biomassa sesudah panen", f"{dp['bio_sesudah']:,.1f} kg".replace(",", "X").replace(".", ",").replace("X", "."))
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        etk = ["Sebelum panen", "Dipanen", "Sesudah panen"]
        bars = ax.bar(etk, [dp['bio_sebelum'], dp['bio_panen'], dp['bio_sesudah']],
                      color=["#2a6fb5", "#c8601a", "#4a7c2f"], width=0.55)
        ax.bar_label(bars, fmt="%.0f", fontsize=9)
        ax.set_ylabel("Biomassa (kg)"); ax.grid(axis="y", alpha=.3)
        st.pyplot(fig, width="content"); plt.close(fig)
        if dp.get("aktual"):
            st.caption("Populasi memakai data aktual dari dataset pada hari panen (kolom Populasi_Sebelum_Panen, "
                       "Populasi_Dipanen, Populasi_Sisa_Panen). Biomassa = populasi × bobot rata-rata panen "
                       "(Tonase_Panen ÷ Populasi_Dipanen). Jika persentase panen diubah dari nilai dataset, "
                       "populasi dipanen dihitung ulang = persentase × populasi sebelum panen.")
        else:
          st.caption("Rumus: populasi sebelum panen = Biomassa × Size (ekor/kg), dibatasi maksimum populasi tebar kolam; "
                   "populasi dipanen = persentase panen × populasi sebelum panen; sesudah = sebelum − dipanen. "
                   "Biomassa dihitung dengan persentase yang sama (MBW dianggap seragam). "
                   "Ini **perkiraan** dari data hari input (DOC " + str(doc0) + "), bukan hasil sampling pada hari panen, "
                   "sehingga dapat berbeda beberapa persen dari catatan lapangan (lembar DBASE PARTIAL).")
        if dp.get('dibatasi'):
            st.info(f"Perkiraan Biomassa × Size melebihi populasi tebar Pond {pond} ({pp.TEBAR[pond]:,} ekor), "
                    "sehingga populasi dibatasi sebesar populasi tebar.".replace(",", "."))
    with t5:
        f_metrik = BASE / "model_xgb" / "metrik_uji.csv"
        if not f_metrik.exists():
            st.info("Berkas metrik uji (model_xgb/metrik_uji.csv) tidak ditemukan.")
        else:
            mt = pd.read_csv(f_metrik)
            st.markdown("**Akurasi pada data uji** (bukan pada data yang sedang Anda masukkan). "
                        "Aktual = pakan sebenarnya pada hari target; semakin kecil MAPE/RMSE semakin baik.")
            kolom = {"n": "Jumlah uji",
                     "MAPE_XGB": "MAPE XGBoost (%)", "RMSE_XGB": "RMSE XGBoost (kg)",
                     "MAPE_Hybrid": "MAPE Hybrid (%)", "RMSE_Hybrid": "RMSE Hybrid (kg)",
                     "MAPE_FD": "MAPE F/D_std (%)", "RMSE_FD": "RMSE F/D_std (kg)",
                     "MAPE_Persistensi": "MAPE Persistensi (%)", "RMSE_Persistensi": "RMSE Persistensi (kg)",
                     "MAPE_XGB_tanpa_Pakan": "MAPE XGBoost tanpa Pakan (%)",
                     "RMSE_XGB_tanpa_Pakan": "RMSE XGBoost tanpa Pakan (kg)"}
            tampil = mt[[k for k in kolom if k in mt.columns]].rename(columns=kolom)
            fmt = {c: "{:.2f}" for c in tampil.columns if c != "Jumlah uji"}
            st.dataframe(tampil.style.format(fmt), hide_index=True, width="stretch")

            r1 = mt.iloc[0]
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            nama_m = ["XGBoost", "F/D_std (standar)", "Persistensi (pakan hari ini)"]
            nilai_m = [r1["MAPE_XGB"], r1["MAPE_FD"], r1["MAPE_Persistensi"]]
            bars = ax.bar(nama_m, nilai_m, color=["#2a6fb5", "#4a7c2f", "#c8601a"], width=0.55)
            ax.bar_label(bars, fmt="%.2f", fontsize=9)
            ax.set_ylabel("MAPE (%)"); ax.grid(axis="y", alpha=.3)
            ax.tick_params(axis="x", labelsize=8)
            st.pyplot(fig, width="content"); plt.close(fig)
            st.caption(f"Pada data uji (n = {int(r1['n'])}): MAPE XGBoost {r1['MAPE_XGB']:.2f}% "
                       f"| F/D_std {r1['MAPE_FD']:.2f}% | Persistensi {r1['MAPE_Persistensi']:.2f}%. "
                       "Data uji: 5 kolam, pembagian latih/uji 80:20 berdasarkan waktu. "
                       "Hybrid hanya berbeda dari XGBoost pada hari panen parsial.")
    with t4:
        st.markdown(f"""
- **Model:** satu model XGBoost yang memprediksi pakan hari berikutnya (t+1) dari data hari ini, dilatih pada data latih.
- **Fitur:** {", ".join(pp.FITUR)}.
- **Hiperparameter:** 500 pohon, learning rate 0,05, kedalaman maksimum 3, subsample 0,8, colsample 0,8.
- **Koreksi fuzzy:** Mamdani, 9 aturan, defuzzifikasi Center of Area (CoA); hanya aktif pada hari panen parsial.
- **Catatan:** aplikasi ini prototipe alat bantu keputusan, bukan pengganti penilaian teknisi tambak.""")
        st.markdown("**Keterangan fitur masukan**")
        st.dataframe(pd.DataFrame([(KET[k][0], KET[k][1]) for k in pp.FITUR], columns=["Fitur", "Keterangan"]),
                     hide_index=True, width="stretch")
else:
    if True:
        st.info("Isi data pada panel kiri lalu tekan **Prediksi Pakan**. Nilai awal adalah contoh data Pond 2 pada DOC 88.")
