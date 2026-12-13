"""Aplikasi Streamlit: Sistem Cerdas Penjadwalan UMKM Kuliner Kendari saat Pemadaman Listrik.

Jalankan lokal:  streamlit run app.py
"""
import datetime as dt
import os

import pandas as pd
import sklearn
import streamlit as st

from inti import (MesinAturan, encode, fakta_dari, kat_durasi, kat_jam, muat_artefak,
                  overlap_menit, proba_penuh)

st.set_page_config(page_title="Penjadwalan UMKM saat Pemadaman Listrik", page_icon="💡", layout="wide")


@st.cache_resource
def muat():
    return muat_artefak("model")


if not os.path.exists("model/konfigurasi.json"):
    st.error("Folder `model/` belum berisi `model_nb.pkl`, `model_rf.pkl`, `konfigurasi.json`, dan "
             "`aturan.json`. Salin keempat berkas itu dari folder `output/` hasil notebook.")
    st.stop()

cfg, data_aturan, nb, rf = muat()
LABEL = cfg["label"]
nama_model = {"naive_bayes": "Naive Bayes", "random_forest": "Random Forest"}
tampil = lambda s: s.replace("_", " ")

st.title("💡 Penjadwalan UMKM Kuliner Kendari saat Pemadaman Listrik")
st.caption("Naive Bayes + Random Forest (prediksi prioritas penyesuaian jadwal) → Forward Chaining + Certainty Factor (rekomendasi tindakan)")

if cfg.get("mode_label") != "pakar":
    st.warning("Model ini dilatih dengan label **rubrik** (bukan penilaian pakar). Hasilnya menggambarkan "
               "kemampuan model meniru rubrik, bukan prediksi dampak nyata.")
if cfg.get("versi_sklearn") and cfg["versi_sklearn"] != sklearn.__version__:
    st.warning(f"Versi scikit-learn berbeda (model: {cfg['versi_sklearn']}, aplikasi: {sklearn.__version__}). "
               "Samakan di requirements.txt agar hasil konsisten.")

# ---------------- masukan ----------------
kiri, kanan = st.columns(2)
with kiri:
    st.subheader("Profil usaha")
    jenis = st.selectbox("Jenis usaha kuliner", cfg["kategori"]["jenis_kuliner"], format_func=tampil)
    ket = st.radio("Ketergantungan pada listrik", ["rendah", "sedang", "tinggi"], index=2, horizontal=True)
    genset = st.radio("Punya genset?", ["tidak", "ya"], horizontal=True)
    bahan = st.radio("Bahan mudah rusak (perlu pendingin)?", ["tidak", "ya"], index=1, horizontal=True)
    sibuk_awal = st.time_input("Jam sibuk mulai", dt.time(11, 0))
    sibuk_akhir = st.time_input("Jam sibuk selesai", dt.time(14, 0))
with kanan:
    st.subheader("Skenario pemadaman")
    jenis_pd = st.radio("Jenis pemadaman", ["bergilir", "terencana", "gangguan"], horizontal=True)
    mulai = st.time_input("Pemadaman mulai pukul", dt.time(12, 0))
    durasi = st.slider("Perkiraan durasi (jam)", 0.5, 8.0, 3.0, 0.5)
    st.caption("Isi sesuai pengumuman PLN. Pada gangguan, durasi hanya perkiraan.")

# ---------------- aturan yang dapat diubah (demo) ----------------
st.subheader("Aturan dan nilai CF")
if "tabel_aturan" not in st.session_state:
    st.session_state["tabel_aturan"] = pd.DataFrame([
        {"id": a["id"], "premis": " ∧ ".join(a["premis"]), "kesimpulan": a["kesimpulan"], "cf": a["cf"], "aktif": True}
        for a in data_aturan["aturan"]])
st.session_state.setdefault("reset_aturan", 0)
with st.expander("Lihat/ubah aturan (untuk demo): ubah nilai CF atau matikan aturan lalu klik Analisis lagi"):
    edit = st.data_editor(st.session_state["tabel_aturan"], hide_index=True, width="stretch",
                          key=f"editor_aturan_{st.session_state['reset_aturan']}",
                          disabled=["id", "premis", "kesimpulan"],
                          column_config={"cf": st.column_config.NumberColumn("cf", min_value=0.0, max_value=1.0, step=0.05)})
    if st.button("Kembalikan ke nilai awal"):
        st.session_state["reset_aturan"] += 1   # kunci baru -> editor kembali ke data awal
        st.rerun()

# ---------------- analisis ----------------
if st.button("Analisis", type="primary"):
    ps = mulai.hour * 60 + mulai.minute
    pe = int(round(ps + durasi * 60)) % 1440
    us, ue = sibuk_awal.hour * 60 + sibuk_awal.minute, sibuk_akhir.hour * 60 + sibuk_akhir.minute
    ov = overlap_menit(ps, pe, us, ue)
    fitur = {"jenis_kuliner": jenis, "ketergantungan_listrik": ket, "punya_genset": genset,
             "bahan_mudah_rusak": bahan, "jenis_pemadaman": jenis_pd, "durasi_kat": kat_durasi(durasi),
             "jam_mulai_kat": kat_jam(ps),
             "overlap_jam_sibuk": "ya" if ov >= cfg["min_overlap_menit"] else "tidak"}
    X = encode(pd.DataFrame([fitur]), cfg)
    pb = {"naive_bayes": proba_penuh(nb, X)[0], "random_forest": proba_penuh(rf, X)[0]}
    dipakai = cfg["model_terpilih"]

    aktif = edit[edit["aktif"]]
    aturan = [(r["id"], r["premis"].split(" ∧ "), r["kesimpulan"], float(r["cf"])) for _, r in aktif.iterrows()]
    hasil = MesinAturan(aturan, cfg["ambang_cf"]).inferensi(fakta_dari(fitur, pb[dipakai], cfg))

    st.divider()
    st.subheader(f"Prioritas penyesuaian jadwal (model terpilih: {nama_model[dipakai]})")
    kol = st.columns(3)
    for i, c in enumerate(LABEL):
        kol[i].metric(c.capitalize(), f"{pb[dipakai][i]:.0%}")
    st.bar_chart(pd.DataFrame({nama_model[k]: v for k, v in pb.items()}, index=LABEL))
    st.caption(f"Irisan pemadaman dengan jam sibuk: {ov:.0f} menit → bentrok: **{fitur['overlap_jam_sibuk']}**")

    st.subheader("Rekomendasi tindakan")
    spesifik = [(k, v) for k, v in hasil["rekomendasi"] if k not in data_aturan["umum"]]
    umum = [(k, v) for k, v in hasil["rekomendasi"] if k in data_aturan["umum"]]
    if not hasil["rekomendasi"]:
        st.info("Tidak ada aturan yang terpicu.")
    for k, v in spesifik + umum:
        st.markdown(f"**{data_aturan['rekomendasi'].get(k, k)}**")
        st.progress(min(max(v, 0.0), 1.0), text=f"Certainty factor {v:.2f}")

    with st.expander("Jejak penalaran (aturan yang terpicu)"):
        st.dataframe(pd.DataFrame(hasil["jejak"], columns=["aturan", "premis", "kesimpulan", "CF aturan", "CF premis", "CF hasil"])
                     .assign(premis=lambda d: d["premis"].apply(" ∧ ".join)), hide_index=True, width="stretch")
    st.caption("Alat bantu keputusan. Selalu utamakan pengumuman resmi PLN.")

with st.expander("Tentang sistem dan keterbatasan"):
    st.markdown(
        "- **Data:** profil UMKM bersifat sintetis (dibuat dengan bantuan AI); jadwal pemadaman dikumpulkan dari pemberitaan, "
        "bukan data resmi PLN.\n"
        f"- **Label:** {cfg.get('mode_label', '-')}.\n"
        "- **Metode:** Naive Bayes dan Random Forest memprediksi prioritas; forward chaining dengan certainty factor menyusun rekomendasi.\n"
        "- Hasil adalah alat bantu, bukan jaminan. Nilai CF aturan merupakan keputusan rancangan peneliti.")
